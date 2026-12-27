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
    ament_auto_add_gtest(test_motion_tracking_controller test/test_motion_tracking_controller.cpp ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF)
    target_compile_definitions(test_motion_tracking_controller PRIVATE LIBRARY="$<TARGET_FILE:${PROJECT_NAME}>")
    find_package(ament_cmake_pytest REQUIRED)
    ament_add_pytest_test(test_python test TIMEOUT 120 ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF)
endif()

ament_auto_package(
    INSTALL_TO_SHARE config launch
)
