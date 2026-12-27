from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetLaunchConfiguration
from legged_bringup.bringup import PathArgument, bringup


def generate_launch_description():
    # Not recorded: what Unitree's own programs and ROS itself publish, and ros2_control's values repeated with their names
    exclude_regex = (
        r'(/EstimatorData|/SymState(_back)?|/api/.*'
        r'|/arm/action/state|/arm_sdk'
        r'|/audio_msg|/audiosender|/config_change_status'
        r'|/dex3/(left|right)/(cmd|state)'
        r'|/frontvideostream|/gnss'
        r'|/gpt_(cmd|state)|/gptflowfeedback'
        r'|/lf/(bmsstate|dex3/(left|right)/state|lowstate|mainboardstate|'
        r'odommodestate|secondary_imu|sportmodestate)'
        r'|/low(cmd|state)|/multiplestate|/odommodestate'
        r'|/parameter_events|/public_network_status|/rosout'
        r'|/rtc/(state|status)|/secondary_imu|/selftest'
        r'|/servicestate(activate)?|/slam_info|/sportmodestate'
        r'|/utlidar/range_info|/videohub/inner'
        r'|/webrtc(req|res)|/wirelesscontroller)'
        r'|/controller_manager/introspection_data/full'
        r'|/controller_manager/statistics/full'
    )
    return bringup('motion_tracking_controller', 'unitree_description', simulation=False, active=['standby_controller'], actions=[
        DeclareLaunchArgument('network_interface'),
        PathArgument('policy_path', description='ONNX file of the policy'),
        DeclareLaunchArgument('start_step', default_value='0', description='Time step at which the motion starts'),
        DeclareLaunchArgument('ext_pos_corr', default_value='false', description='Position and height from the odometry on /glim/odom'),
        SetLaunchConfiguration('odometry', '/glim/odom'),
        ExecuteProcess(cmd=['ros2', 'bag', 'record', '-s', 'mcap', '-a', '--exclude-regex', exclude_regex], output='screen'),
    ])
