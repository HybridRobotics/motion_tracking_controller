#include <gtest/gtest.h>
#include <legged_controllers/testing/TestedController.h>
#include <legged_rl_controllers/testing/network_file.h>

using legged::vector_t;

// Runs a policy whose actions are its observations: the joints of the motion in the last two steps, and where the motion wants the
// anchor, seen from the robot. The motion has one joint, at 1 rad and with the time step as its velocity, and two bodies. The anchor is
// the second one: it looks backwards, leans to its side, and goes 2 m ahead and 1 m to its left in each time step.
static legged::TestedController tracker(const std::string& anchor = "a_link", const std::string& bodies = "base,a_link") {
  const std::vector<legged::NetworkPart> network{{"obs", "actions", 13},
                                                 {"time_step", "joint_pos", 1, {1}, {0}},  // at time step 0, and what each time step adds
                                                 {"time_step", "joint_vel", 1, {0}, {1}},
                                                 {"time_step", "body_pos_w", 6, {9, 9, 9, 3, 2, 0.5}, {0, 0, 0, -2, -1, 0}},
                                                 {"time_step", "body_quat_w", 8, {1, 0, 0, 0, 0, 0, 0.8, 0.6}, {0, 0, 0, 0, 0, 0, 0, 0}}};
  const std::string joints = "a,b,c,d,e,f,g,h,i,j,k,l,m", ones = "1,1,1,1,1,1,1,1,1,1,1,1,1", zeros = "0,0,0,0,0,0,0,0,0,0,0,0,0";
  std::map<std::string, std::string> metadata{
      {"joint_names", joints}, {"joint_stiffness", ones}, {"joint_damping", ones}, {"default_joint_pos", zeros}, {"action_scale", "1"}};
  metadata.insert({{"command_names", "motion"}, {"anchor_body_name", anchor}, {"body_names", bodies}});
  metadata.insert({{"observation_names", "command,motion_anchor_pos_b,motion_anchor_ori_b"}, {"observation_history_lengths", "2,1,1"}});
  const auto policy = legged::writeNetwork("policy.onnx", network, metadata);
  const auto robot = legged::robotWith({"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"});
  return {LIBRARY, "legged::MotionTrackingController", robot, 50, {{"policy.path", policy}, {"motion.start_step", 7}}};
}

TEST(MotionTrackingController, EachStartPutsTheMotionWhereTheRobotStandsAndInItsHeading) {
  auto controller = tracker();
  // Position and velocity of the joint in two steps, the position of the anchor, and the rows of the first two columns of its rotation:
  // it leans by 32.5 degrees more than that of the robot
  const vector_t atTheStart{{1, 7, 1, 7, 0, 0, 0, 1, 0, 0, 0.8432, 0, 0.5376}};
  const vector_t oneTimeStepLater{{1, 7, 1, 8, 2, 0.28, -0.96, 1, 0, 0, 0.8432, 0, 0.5376}};
  for (const double x : {5, 8}) {
    // The robot stands upright and looks to its left. Its first joint leans the anchor to the side.
    controller.model->getGeneralizedPosition().head<8>() << x, 6, 1, 0, 0, 0.6, 0.8, 2 * std::atan(0.75);
    controller.model->update();
    controller.start();
    EXPECT_TRUE(controller.update());
    EXPECT_EQ(controller.commands("stiffness"), vector_t::Ones(13));
    EXPECT_TRUE(controller.commands("position").isApprox(atTheStart, 1e-6)) << controller.commands("position").transpose();
    EXPECT_TRUE(controller.update(2));  // each observes the motion of the last run
    EXPECT_TRUE(controller.commands("position").isApprox(oneTimeStepLater, 1e-6)) << controller.commands("position").transpose();
  }
}

TEST(MotionTrackingController, RefusesAPolicyWhoseMotionItCannotPlace) {
  EXPECT_THROW(tracker("torso"), std::runtime_error);
  EXPECT_THROW(tracker("a_link", "a_link"), std::runtime_error);  // the motion has two bodies
}
