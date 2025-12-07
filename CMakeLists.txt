cmake_minimum_required(VERSION 3.15)
project(tensor_ops)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

python_add_library(tensor_ops MODULE src/main.cpp WITH_SOABI)
target_link_libraries(tensor_ops PRIVATE pybind11::headers)

target_compile_features(tensor_ops PRIVATE cxx_std_17)
install(TARGETS tensor_ops DESTINATION .)