# BeyondMimic Motion Tracking Inference

[[Website]](https://beyondmimic.github.io/)
[[Arxiv]](https://arxiv.org/abs/2508.08241)
[[Video]](https://youtu.be/RS_MtKVIAzY)

This repository provides the inference pipeline for motion tracking policies in BeyondMimic. The pipeline is implemented
in C++ using the ONNX CPU inference engine. One ONNX file holds everything: the policy, the reference motion, which it
returns for a time step beside the action, and in its metadata the model parameters (joint order, impedance, etc.).
See [this script](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/utils/exporter.py)
for details on exporting models.

This repo also serves as an example of how to implement a custom controller using the
[legged_control2](https://qiayuanl.github.io/legged_control2_doc/) framework.

## Installation

### Dependencies

This software is built on
the [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html#ubuntu-deb-packages), which
needs to be installed first. Additionally, this code base depends on `legged_control2`.

### Install `legged_control2`

Pre-built binaries for `legged_control2` are available on ROS 2 Jazzy. We recommend first reading
the [full documentation](https://qiayuanl.github.io/legged_control2_doc/overview.html).

Specifically, For this repo, follow
the [Debian Source installation](https://qiayuanl.github.io/legged_control2_doc/installation.html#debian-source-recommended).
Additionally, install Unitree-specific packages:

```bash
# Add debian source
echo "deb [trusted=yes] https://github.com/qiayuanl/unitree_buildfarm/raw/noble-jazzy-amd64/ ./" | sudo tee /etc/apt/sources.list.d/qiayuanl_unitree_buildfarm.list
echo "yaml https://github.com/qiayuanl/unitree_buildfarm/raw/noble-jazzy-amd64/local.yaml jazzy" | sudo tee /etc/ros/rosdep/sources.list.d/1-qiayuanl_unitree_buildfarm.list
sudo apt-get update
```

```bash
# Install packages
sudo apt-get install ros-jazzy-unitree-description
sudo apt-get install ros-jazzy-unitree-systems
```

### Build Package

This version needs `legged_control2` 4.0.0 or newer. If you have an older one, run `sudo apt update && sudo apt upgrade`,
pull this repo, delete the folders `build` and `install` of your workspace, and build again.

Create a ROS 2 workspace if you don't have one. Below we use `~/colcon_ws` as an example.

```bash
mkdir -p ~/colcon_ws/src
```

Clone this repo into the `src` of workspace.

```bash
cd ~/colcon_ws/src
git clone https://github.com/HybridRobotics/motion_tracking_controller.git
cd ../
```

Install dependencies automatically:

```bash
rosdep install --from-paths src --ignore-src -r -y
```

Build the package:

```bash
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=RelwithDebInfo --packages-up-to motion_tracking_controller
source install/setup.bash
```

## Basic Usage

The launch files take the ONNX file that the training exports. If your run is on WandB, download the file from the
`Files` tab of the run first.

### Sim-to-Sim

We provide a launch file for running the policy in MuJoCo simulation.

```bash
ros2 launch motion_tracking_controller mujoco.launch.py policy_path:=<your_onnx_file_path>
```

### Real Experiments

> ⚠️ **Disclaimer**  
> Running these models on real robots is **dangerous** and entirely at your own risk.  
> They are provided **for research only**, and we accept **no responsibility** for any harm, damage, or malfunction.

1. Connect to the robot via ethernet cable.
2. Set the ethernet adapter to static IP: `192.168.123.11`.
3. Use `ifconfig` to find the `<network_interface>`, (e.g.,`eth0` or `enp3s0`).

```bash
export ROS_DOMAIN_ID=1  # in every ROS 2 terminal: ROS 2 discovery on the robot's DDS domain 0 stalls its state stream
ros2 launch motion_tracking_controller real.launch.py network_interface:=<network_interface> policy_path:=<your_onnx_file_name>.onnx
```

The robot should enter standby controller in the beginning.
Use the Unitree remote (joystick) to start and stop the policy:

- Standby controller (joint position control; it does not balance, and pulls a lying robot up hard): `L1 + A`
- Motion tracking controller (the policy): `R1 + A`
- E-stop (damping): `B`

## Code Structure

This section will be especially helpful if you decide to write your own legged_control2 controller.
For a minimal starting point, check
the [legged_template_controller](https://github.com/qiayuanl/legged_template_controller).

Below is an overview of the code structure for this repository:

- **`src`**
    - **`MotionTrackingController`** The whole controller. It inherits from `RlController`, which runs the policy and
      applies its actions, and adds two things:
        - `observationTerms()` adds what the policy may observe, as functions by name: the names are those of the
          training code. The one called `time_step` fills the policy's input of that name, and `network_->output()`
          returns the reference motion.
        - `on_activate()` places the reference motion where the robot stands, in the direction that it faces.

- **`launch`**
    - Includes launch files like `mujoco.launch.py` and `real.launch.py` for simulation and real robot execution.
- **`config`**
    - `controllers.yaml` holds the parameters of the controllers, `joy.yaml` says which controllers a joystick button runs.

## Tests

```bash
colcon test --packages-select motion_tracking_controller && colcon test-result --verbose
```

They need no robot, and they command nothing outside themselves.
