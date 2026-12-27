cmake_minimum_required(VERSION 3.8)
project(motion_tracking_controller)

add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

ament_auto_add_library(
    ${PROJECT_NAME}
    SHARED
    DIRECTORY src
)

pluginlib_export_plugin_description_file(controller_interface motion_tracking_controller.xml)

if(BUILD_TESTING)
    ament_auto_add_gtest(test_tracking test/test_tracking.cpp
        ENV CUDA_VISIBLE_DEVICES= ROS_AUTOMATIC_DISCOVERY_RANGE=OFF)  # on the CPU: there is no engine for its networks
    target_compile_definitions(test_tracking PRIVATE LIBRARY="$<TARGET_FILE:${PROJECT_NAME}>")
    find_package(ament_cmake_pytest REQUIRED)
    ament_add_pytest_test(test_launch test/test_launch.py ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF)
endif()

ament_auto_package(
    INSTALL_TO_SHARE config launch
)
