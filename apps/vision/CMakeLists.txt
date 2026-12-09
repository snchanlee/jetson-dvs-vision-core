cmake_minimum_required(VERSION 3.24)
project(jetson_vision LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 87)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
find_package(CUDAToolkit REQUIRED)
find_package(CURL REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(HTTPLIB REQUIRED IMPORTED_TARGET cpp-httplib)
pkg_check_modules(GSTREAMER REQUIRED IMPORTED_TARGET gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
find_library(TENSORRT_LIBRARY NAMES nvinfer libnvinfer.so.10 REQUIRED)

add_library(vision_native SHARED gpu/tensorrt_engine.cpp gpu/preprocess.cu)
target_include_directories(vision_native PUBLIC include PRIVATE gpu /usr/include/aarch64-linux-gnu)
target_link_libraries(vision_native PRIVATE CUDA::cudart ${TENSORRT_LIBRARY})
target_compile_options(vision_native PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)

add_library(vision_camera STATIC src/common.cpp src/camera_config.cpp src/camera.cpp src/gst_capture.cpp)
target_include_directories(vision_camera PUBLIC include /usr/include/opencv4)
target_link_libraries(vision_camera PUBLIC Threads::Threads PkgConfig::GSTREAMER
                      opencv_core opencv_imgproc opencv_videoio)
target_compile_options(vision_camera PRIVATE -Wall -Wextra -Wpedantic)

add_library(image_cuda STATIC gpu/image_jpeg.cu)
target_include_directories(image_cuda PRIVATE include)
target_link_libraries(image_cuda PRIVATE CUDA::cudart CUDA::nvjpeg)

add_library(vision_core STATIC src/pipeline.cpp src/sparse_image.cpp src/model_client.cpp src/image_transport.cpp src/base64_neon.c)
target_include_directories(vision_core PUBLIC include /usr/include/opencv4)
target_link_libraries(vision_core PRIVATE image_cuda)
target_link_libraries(vision_core PUBLIC vision_camera vision_native CURL::libcurl Threads::Threads
                      opencv_core opencv_imgproc opencv_imgcodecs opencv_videoio)
target_compile_options(vision_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(vision-studio src/main.cpp src/server.cpp src/warmup.cpp)
target_link_libraries(vision-studio PRIVATE vision_core PkgConfig::HTTPLIB)
target_compile_options(vision-studio PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(vision_native PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set_target_properties(vision-studio PROPERTIES BUILD_RPATH_USE_ORIGIN TRUE BUILD_RPATH "$ORIGIN/lib")

add_executable(vision-guard src/guard_main.cpp src/supervisor.cpp src/common.cpp)
target_include_directories(vision-guard PRIVATE include)
target_link_libraries(vision-guard PRIVATE Threads::Threads)
target_compile_options(vision-guard PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()
add_executable(vision-tests tests/contracts.cpp)
target_link_libraries(vision-tests PRIVATE vision_core)
add_test(NAME contracts COMMAND vision-tests)

add_executable(vlm-ablation bench/vlm_ablation.cpp)
target_link_libraries(vlm-ablation PRIVATE vision_core)

add_executable(dvs-policy-replay bench/dvs_policy_replay.cpp)
target_link_libraries(dvs-policy-replay PRIVATE vision_core)

add_executable(camera-probe tools/camera_probe.cpp)
target_link_libraries(camera-probe PRIVATE vision_camera)
add_test(NAME camera-test-pattern COMMAND camera-probe ${CMAKE_SOURCE_DIR}/configs/camera-test-720p.json)

add_executable(cpu-memory bench/cpu_memory.cpp)
target_compile_options(cpu-memory PRIVATE -O3 -march=armv8.2-a+dotprod)
target_link_libraries(cpu-memory PRIVATE Threads::Threads)

add_executable(dvs-yolo tools/dvs_yolo.cpp)
target_link_libraries(dvs-yolo PRIVATE vision_native)
target_compile_options(dvs-yolo PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(dvs-yolo PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}/lib")
