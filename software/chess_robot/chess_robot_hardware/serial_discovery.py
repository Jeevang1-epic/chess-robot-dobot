"""Passive OS serial port discovery without opening any hardware port."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import stat

try:
    import grp
except ImportError:  # Windows
    grp = None

from .safety import SafetyFault


@dataclass(frozen=True)
class SerialPortInfo:
    path: str
    resolved_device: str
    by_id_links: tuple[str, ...]
    exists: bool
    is_char_device: bool
    readable: bool
    writable: bool
    group_name: str | None
    usb_metadata: dict[str, str]


def _read_sysfs_usb_metadata(sys_tty_root: Path, tty_name: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    tty_entry = sys_tty_root / tty_name
    try:
        if tty_entry.is_file() and not tty_entry.is_symlink():
            raw_tty = tty_entry.read_text(encoding="utf-8", errors="replace").strip()
            if raw_tty:
                tty_entry = (tty_entry.parent / raw_tty).resolve()
    except OSError:
        pass
    device_dir = tty_entry / "device"
    if not device_dir.exists():
        return metadata
    try:
        if device_dir.is_file() and not device_dir.is_symlink():
            raw_dev = device_dir.read_text(encoding="utf-8", errors="replace").strip()
            current = (device_dir.parent / raw_dev).resolve() if raw_dev else device_dir.resolve()
        else:
            current = device_dir.resolve()
    except OSError:
        return metadata
    fields = ("idVendor", "idProduct", "serial", "manufacturer", "product")
    for _ in range(4):
        for field in fields:
            candidate = current / field
            if field not in metadata and candidate.is_file():
                try:
                    text = candidate.read_text(encoding="utf-8", errors="replace").strip()
                    if text:
                        metadata[field] = text
                except OSError:
                    pass
        if current.parent == current:
            break
        current = current.parent
    return metadata


def discover_serial_ports(
    *, dev_root: str | Path = "/dev", sys_tty_root: str | Path = "/sys/class/tty"
) -> tuple[SerialPortInfo, ...]:
    """Passively inspect OS serial device nodes without opening any port."""
    dev_path = Path(dev_root)
    sys_path = Path(sys_tty_root)
    by_id_dir = dev_path / "serial" / "by-id"
    by_id_map: dict[str, list[str]] = {}
    unresolved_links: list[tuple[str, str]] = []

    if by_id_dir.is_dir():
        for entry in sorted(by_id_dir.iterdir(), key=lambda p: p.name):
            link_str = str(entry)
            try:
                if entry.is_symlink():
                    raw_target = os.readlink(entry)
                    target = (entry.parent / raw_target).resolve()
                elif entry.is_file():
                    raw_target = entry.read_text(encoding="utf-8", errors="replace").strip()
                    target = (entry.parent / raw_target).resolve() if raw_target else entry.resolve()
                else:
                    target = entry.resolve()
                by_id_map.setdefault(str(target), []).append(link_str)
            except OSError:
                unresolved_links.append((link_str, link_str))

    candidates: set[str] = set(by_id_map.keys())
    if dev_path.is_dir():
        for pattern in ("ttyACM*", "ttyUSB*"):
            for node in sorted(dev_path.glob(pattern), key=lambda p: p.name):
                try:
                    candidates.add(str(node.resolve()))
                except OSError:
                    candidates.add(str(node))

    results: list[SerialPortInfo] = []
    for resolved_str in sorted(candidates):
        resolved = Path(resolved_str)
        links = tuple(sorted(by_id_map.get(resolved_str, ())))
        preferred = links[0] if links else resolved_str
        exists = False
        is_char = False
        group_name = None
        try:
            st = os.stat(resolved, follow_symlinks=True)
            exists = True
            is_char = stat.S_ISCHR(st.st_mode)
            if grp is not None:
                try:
                    group_name = grp.getgrgid(st.st_gid).gr_name
                except KeyError:
                    group_name = str(st.st_gid)
        except OSError:
            pass
        readable = bool(exists and os.access(resolved, os.R_OK))
        writable = bool(exists and os.access(resolved, os.W_OK))
        usb_meta = _read_sysfs_usb_metadata(sys_path, resolved.name)
        results.append(
            SerialPortInfo(
                path=preferred,
                resolved_device=resolved_str,
                by_id_links=links,
                exists=exists,
                is_char_device=is_char,
                readable=readable,
                writable=writable,
                group_name=group_name,
                usb_metadata=usb_meta,
            )
        )

    for link_str, target_str in unresolved_links:
        results.append(
            SerialPortInfo(
                path=link_str,
                resolved_device=target_str,
                by_id_links=(link_str,),
                exists=False,
                is_char_device=False,
                readable=False,
                writable=False,
                group_name=None,
                usb_metadata={},
            )
        )
    return tuple(results)


def diff_serial_ports(
    before: tuple[SerialPortInfo, ...] | list[SerialPortInfo],
    after: tuple[SerialPortInfo, ...] | list[SerialPortInfo],
) -> SerialPortInfo:
    """Identify a single newly connected serial port from before/after snapshots."""
    before_set = {p.resolved_device for p in before}
    after_map = {p.resolved_device: p for p in after}
    removed = sorted(before_set - set(after_map.keys()))
    if removed:
        raise SafetyFault(
            f"Unexpected serial device removal during discovery: {removed}"
        )
    added = [after_map[k] for k in sorted(set(after_map.keys()) - before_set)]
    if not added:
        raise SafetyFault("No new serial port detected between discovery snapshots")
    if len(added) > 1:
        paths = [p.path for p in added]
        raise SafetyFault(
            f"Ambiguous serial discovery: multiple ports appeared simultaneously: {paths}"
        )
    port = added[0]
    if not (port.exists and port.is_char_device and port.readable and port.writable):
        raise SafetyFault(
            f"Discovered port '{port.path}' ({port.resolved_device}) is not an accessible character device"
        )
    return port
