from setuptools import find_packages, setup

package_name = 'chess_robot_core'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Chess Robot Maintainers',
    maintainer_email='maintainers@example.com',
    description='Robot-independent chess square coordinates.',
    license='Apache-2.0',
    tests_require=['pytest'],
)
