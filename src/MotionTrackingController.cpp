#include "motion_tracking_controller/MotionTrackingController.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace legged {
namespace {
// The pose with only its rotation about the vertical axis
pinocchio::SE3 level(const pinocchio::SE3& pose) {
  const quaternion_t q(pose.rotation());
  const scalar_t yaw = std::atan2(2 * (q.w() * q.z() + q.x() * q.y()), 1 - 2 * (q.y() * q.y() + q.z() * q.z()));
  return {quaternion_t(std::cos(yaw / 2), 0, 0, std::sin(yaw / 2)).normalized(), pose.translation()};
}

// The first two columns of a rotation matrix, row by row
vector_t firstColumns(const matrix3_t& r) {
  return (vector_t(6) << r(0, 0), r(0, 1), r(1, 0), r(1, 1), r(2, 0), r(2, 1)).finished();
}
}  // namespace

ObservationTerms MotionTrackingController::observationTerms() {
  startStep_ = auto_declare("motion.start_step", 0);
  if (startStep_ < 0) {
    throw std::invalid_argument("motion.start_step is below 0");
  }
  const auto bodies = network_->names("body_names");
  anchor_ = std::find(bodies.begin(), bodies.end(), network_->text("anchor_body_name")) - bodies.begin();
  if (anchor_ == bodies.size()) {
    throw std::runtime_error("The policy's anchor_body_name is not one of its body_names");
  }
  const auto numBodies = static_cast<Eigen::Index>(bodies.size());
  if (network_->output("body_pos_w").size() != 3 * numBodies || network_->output("body_quat_w").size() != 4 * numBodies) {
    throw std::runtime_error("The policy's motion does not have the bodies of its body_names");
  }
  bodyFrames_.clear();
  for (const auto& body : bodies) {
    bodyFrames_.push_back(leggedModel()->getFrameIndex(body));
  }

  // What a function returns for each body of the robot, seen from its anchor
  const auto forBodies = [this](Eigen::Index size, auto function) {
    return [this, size, function] {
      vector_t values(size * static_cast<Eigen::Index>(bodyFrames_.size()));
      for (size_t i = 0; i < bodyFrames_.size(); ++i) {
        values.segment(size * i, size) = function(robotAnchor().actInv(leggedModel()->getPinData().oMf[bodyFrames_[i]]));
      }
      return values;
    };
  };

  auto terms = RlController::observationTerms();
  terms["time_step"] = [this] { return vector_t(vector_t::Constant(1, timeStep_)); };
  terms["motion"] = [this] {
    const vector_t position = network_->output("joint_pos"), velocity = network_->output("joint_vel");
    return (vector_t(position.size() + velocity.size()) << position, velocity).finished();
  };
  // motion_ref_* are older names
  terms["motion_ref_pos_b"] = terms["motion_anchor_pos_b"] = [this] { return vector_t(anchorTarget().translation()); };
  terms["motion_ref_ori_b"] = terms["motion_anchor_ori_b"] = [this] { return firstColumns(anchorTarget().rotation()); };
  terms["robot_body_pos"] = forBodies(3, [](const pinocchio::SE3& pose) { return vector_t(pose.translation()); });
  terms["robot_body_ori"] = forBodies(6, [](const pinocchio::SE3& pose) { return firstColumns(pose.rotation()); });
  return terms;
}

controller_interface::CallbackReturn MotionTrackingController::on_activate(const rclcpp_lifecycle::State& previous_state) {
  RlController::on_activate(previous_state);
  timeStep_ = startStep_;
  network_->step();  // only for the motion at the first time step
  network_->reset();
  worldToMotion_ = level(robotAnchor()) * level(motionAnchor()).inverse();  // it starts where the robot is, and in its direction
  return CallbackReturn::SUCCESS;
}

controller_interface::return_type MotionTrackingController::update(const rclcpp::Time& /*time*/, const rclcpp::Duration& /*period*/) {
  const auto result = step();  // observes the motion of the last run
  ++timeStep_;
  return result;
}

pinocchio::SE3 MotionTrackingController::motionAnchor() const {
  const vector3_t position = network_->output("body_pos_w").segment<3>(3 * anchor_);
  const Eigen::Vector4d wxyz = network_->output("body_quat_w").segment<4>(4 * anchor_);
  return {quaternion_t(wxyz[0], wxyz[1], wxyz[2], wxyz[3]), position};
}

}  // namespace legged

#include "pluginlib/class_list_macros.hpp"

PLUGINLIB_EXPORT_CLASS(legged::MotionTrackingController, controller_interface::ControllerInterface)
