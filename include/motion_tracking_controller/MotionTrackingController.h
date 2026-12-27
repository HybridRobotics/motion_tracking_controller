#pragma once

#include <legged_rl_controllers/RlController.h>

#include <vector>

namespace legged {

// Tracks the one motion that the training exports together with the policy. For a time step, the network returns the action and, whatever
// it observes, the motion: its joints, and its bodies in the world of the motion.
class MotionTrackingController : public RlController {
 public:
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::return_type update(const rclcpp::Time& time, const rclcpp::Duration& period) override;

 protected:
  ObservationTerms observationTerms() override;

  pinocchio::SE3 motionAnchor() const;  // in the world of the motion
  const pinocchio::SE3& robotAnchor() const { return leggedModel()->getPinData().oMf[bodyFrames_[anchor_]]; }
  // Where the motion wants the anchor, seen from the anchor of the robot
  pinocchio::SE3 anchorTarget() const { return robotAnchor().actInv(worldToMotion_ * motionAnchor()); }

  int startStep_{0}, timeStep_{0};
  std::vector<size_t> bodyFrames_;  // of the robot, in the order of the network's body_names
  size_t anchor_{0};                // the place of the anchor in it
  pinocchio::SE3 worldToMotion_{pinocchio::SE3::Identity()};
};

}  // namespace legged
