cmake_minimum_required(VERSION 3.10)

project(ImageConvolutionSerial LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Add the executable
add_executable(img_conv_serial
    image_convolution_serial.cpp
)

# Enable reasonable optimization by default for Release builds
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Optionally, you can set some extra flags (edit/remove as desired)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(img_conv_serial PRIVATE -O2 -Wall -Wextra -Wpedantic)
endif()