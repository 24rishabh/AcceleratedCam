cmake_minimum_required(VERSION 3.10)
project("accelcam")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


add_library(
    accelcam
    SHARED
    # TODO:
)

find_library(log-lib log)
find_library(android-lib android)

target_link_libraries(accelcam
    ${log-lib}
    ${android-lib}
)