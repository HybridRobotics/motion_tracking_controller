from launch.actions import DeclareLaunchArgument, SetLaunchConfiguration
from legged_bringup.bringup import PathArgument, bringup


def generate_launch_description():
    # Nothing holds a simulated robot up, so MuJoCo starts in the policy
    return bringup('motion_tracking_controller', 'unitree_description', simulation=True, active=['walking_controller'], actions=[
        PathArgument('policy_path', description='ONNX file of the policy'),
        DeclareLaunchArgument('start_step', default_value='0', description='Time step at which the motion starts'),
        DeclareLaunchArgument('ext_pos_corr', default_value='false', description='Position and height from the odometry on /mid360'),
        SetLaunchConfiguration('odometry', '/mid360'),
    ])
