find_package(Pangolin REQUIRED)
include_directories(${Pangolin_INCLUDE_DIRS})

add_executable( run_vo run_vo.cpp )
target_link_libraries( run_vo myslam ${Pangolin_LIBRARIES} )