# What the launch files start, and what the buttons run then. No process is started. __file__ is any file that exists.
from legged_bringup.dry_run import buttons, controllers, dry_run_file


def test_the_robot_stands_until_a_button_plays_the_motion():
    processes = dry_run_file('motion_tracking_controller', 'real.launch.py', policy_path=__file__, network_interface='')
    assert controllers(processes)[0] == ['state_estimator', 'standby_controller']
    assert buttons(processes) == {  # R1 + A, L1 + A, B, left stick, Select
        (5, 0): ['walking_controller'], (4, 0): ['state_estimator', 'standby_controller'], (1,): [], (9,): [], (6,): []}
    assert 'mujoco_sim' in [p.name for p in dry_run_file('motion_tracking_controller', 'mujoco.launch.py', policy_path=__file__)]
