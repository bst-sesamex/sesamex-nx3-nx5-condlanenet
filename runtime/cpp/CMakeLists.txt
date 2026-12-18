cmake_minimum_required(VERSION 3.15)
project(condlanenet_culane_deploy VERSION 0.0.1)

include("${CMAKE_CURRENT_SOURCE_DIR}/tools/cmake/common_setup.cmake")

add_executable(condlanenet-culane ${sources})

target_link_libraries(condlanenet-culane ${OpenCV_LIBS} ${BSNN_LIB} ${BSRPC_LIB} pthread stdc++fs dl)
target_link_opencv_sysroot_math(condlanenet-culane)

target_link_options(condlanenet-culane PRIVATE $<$<CONFIG:Release>:-s>)
install(TARGETS condlanenet-culane DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/prebuild/app)
