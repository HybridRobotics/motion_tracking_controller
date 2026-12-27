"""Both launch files evaluate. No process is started."""
import pytest
from legged_bringup.dry_run import buttons, dry_run_file


def dry_run(name, **arguments):
    # Any file that exists
    return dry_run_file('motion_tracking_controller', name, policy_path=__file__, network_interface='', **arguments)


@pytest.mark.parametrize('name, host, active', [
    ('real.launch.py', 'ros2_control_node', 'standby_controller'),
    ('mujoco.launch.py', 'mujoco_sim', 'walking_controller')])
def test_the_robot_starts_with_its_controller(name, host, active):
    processes = dry_run(name, start_step='7')
    assert host in [process.name for process in processes]
    start, = (process for process in processes if '--activate-as-group' in process.arguments)
    assert start.arguments[:3] == ['state_estimator', active, '--activate-as-group']
    assert start.parameters['walking_controller']['policy'] == {'path': __file__}
    assert start.parameters['walking_controller']['motion'] == {'start_step': 7}
    assert buttons(processes)[5, 0] == ['walking_controller']
    assert buttons(processes)[1,] == []


@pytest.mark.parametrize('name, topic', [('real.launch.py', '/glim/odom'), ('mujoco.launch.py', '/mid360')])
@pytest.mark.parametrize('ext_pos_corr', ['false', 'true'])
def test_the_height_comes_from_the_legs_or_from_the_odometry(name, topic, ext_pos_corr):
    host = next(p for p in dry_run(name, ext_pos_corr=ext_pos_corr) if 'state_estimator' in p.parameters)
    estimation = host.parameters['state_estimator']['estimation']
    external = ext_pos_corr == 'true'
    assert estimation['position']['topic'] == (topic if external else '')
    assert (float(estimation['contact']['height_sensor_noise']) > 1) == external
