"""The G1 plays the motion of a policy in MuJoCo. TRACKING_POLICY names its ONNX file, which is not in this repository."""
import os

import pytest
from legged_simulation.simulated_robot import SimulatedRobot

POLICY = os.environ.get('TRACKING_POLICY')


@pytest.mark.skipif(not POLICY, reason='TRACKING_POLICY does not name an ONNX file')
def test_the_robot_stays_up_while_its_motion_plays():
    with SimulatedRobot('motion_tracking_controller', 'unitree_description', policy_path=POLICY) as robot:
        robot.at(3.0).press('R1', 'A')
        robot.at(8.0)
        assert robot.active == {'state_estimator', 'walking_controller'}
        assert robot.base()[:, 2].min() > 0.5
