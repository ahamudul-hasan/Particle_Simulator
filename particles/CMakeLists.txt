cmake_minimum_required(VERSION 3.24)
project(particles LANGUAGES CXX CUDA)
set(CMAKE_CUDA_STANDARD 17)

find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

add_executable(particles main.cu)
target_link_libraries(particles PRIVATE glfw glad::glad OpenGL::GL)
if(WIN32)
    target_compile_options(particles PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()
