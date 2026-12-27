#include <gtest/gtest.h>
#include <legged_controllers/testing/TestedController.h>
#include <legged_rl_controllers/testing/network_file.h>

#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

namespace {
using legged::TestedController;
using legged::vector3_t;
using legged::vector_t;

// Ten joints, as many as numbers in each observation of these tests
std::string robot() {
  std::string urdf = "<robot name='robot'><link name='pelvis'/>";
  for (const std::string joint : {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"}) {
    urdf += "<link name='" + joint + "_link'/><joint name='" + joint + "' type='revolute'><parent link='pelvis'/><child link='" + joint +
            "_link'/><limit effort='1' velocity='1'/></joint>";
  }
  return urdf + "</robot>";
}

class MotionTrackingController : public testing::Test {
 protected:
  void SetUp() override { rclcpp::init(0, nullptr); }
  void TearDown() override { rclcpp::shutdown(); }

  // A policy that returns its observation as its action, with these entries instead of those of its metadata. The anchor of its motion is
  // the second body: it looks backwards, leans to the side, and goes 2 m ahead and 1 m to its left in each time step. The velocity of its
  // joint is the time step.
  static TestedController make(std::map<std::string, std::string> metadata, int startStep = 7) {
    const std::string ones = "1,1,1,1,1,1,1,1,1,1";
    metadata.merge(std::map<std::string, std::string>{{"observation_names", "motion_anchor_pos_b,motion_anchor_ori_b,time_step"},
                                                      {"command_names", "motion"},
                                                      {"anchor_body_name", "pelvis"},
                                                      {"body_names", "a_link,pelvis"},
                                                      {"joint_names", "a,b,c,d,e,f,g,h,i,j"},
                                                      {"joint_stiffness", ones},
                                                      {"joint_damping", ones},
                                                      {"default_joint_pos", "0,0,0,0,0,0,0,0,0,0"},
                                                      {"action_scale", "1"}});
    const auto path = legged::writeNetwork("motion.onnx",
                                           {{"obs", "actions", 10},
                                            {"time_step", "body_pos_w", 6, false, {9, 9, 9, 3, 2, 0.5}, {0, 0, 0, -2, -1, 0}},
                                            {"time_step", "body_quat_w", 8, false, {1, 0, 0, 0, 0, 0, 0.6, 0.8}, {0, 0, 0, 0, 0, 0, 0, 0}},
                                            {"time_step", "joint_pos", 1, false, {1}, {0}},
                                            {"time_step", "joint_vel", 1, false, {0}, {1}}},
                                           metadata);
    return {LIBRARY, "legged::MotionTrackingController", robot(), 50, {{"policy.path", path}, {"motion.start_step", startStep}}};
  }
};
}  // namespace

TEST_F(MotionTrackingController, EachStartPutsTheMotionWhereTheRobotStandsAndInItsDirection) {
  auto tracker = make({});
  const auto expectObservation = [&](const vector3_t& position, double timeStep) {
    vector_t expected(10);
    expected << position, 1, 0, 0, 0.96, 0, -0.28, timeStep;  // the motion leans 16 degrees less than the robot
    EXPECT_TRUE(tracker.commands("position").isApprox(expected, 1e-6)) << tracker.commands("position").transpose();
  };
  const legged::quaternion_t leftAndLyingOnItsSide(Eigen::AngleAxisd(M_PI / 2, vector3_t::UnitZ()) *
                                                   Eigen::AngleAxisd(M_PI / 2, vector3_t::UnitX()));
  for (const double x : {5, 8}) {
    tracker.model->getGeneralizedPosition().head<7>() << x, 6, 1, leftAndLyingOnItsSide.coeffs();
    tracker.model->update();
    tracker.start();
    ASSERT_TRUE(tracker.update());
    expectObservation({0, 0, 0}, 7);
    ASSERT_TRUE(tracker.update());  // observes the motion of the last run
    ASSERT_TRUE(tracker.update());
    expectObservation({2, 0, -1}, 9);
  }
}

TEST_F(MotionTrackingController, StartsWithTheJointsAndThenTheVelocitiesOfTheMotionInItsWholeHistory) {
  auto tracker = make({{"observation_names", "command"}, {"observation_history_lengths", "5"}});
  tracker.start();
  ASSERT_TRUE(tracker.update());
  EXPECT_EQ(tracker.commands("position"), (vector_t(10) << 1, 7, 1, 7, 1, 7, 1, 7, 1, 7).finished());
}

TEST_F(MotionTrackingController, RefusesAMotionThatItCannotPlace) {
  EXPECT_THROW(make({{"anchor_body_name", "torso"}}), std::runtime_error);
  EXPECT_THROW(make({{"body_names", "pelvis"}}), std::runtime_error);  // the network has the poses of two bodies
  EXPECT_THROW(make({}, -1), std::runtime_error);
}
