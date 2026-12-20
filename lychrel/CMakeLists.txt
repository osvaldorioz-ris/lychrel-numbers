# Alternativa a setup.py:
#   cmake -S . -B build -Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --config Release   (copia el .so/.pyd resultante junto a system2.py)
cmake_minimum_required(VERSION 3.15)
project(lychrel_s2 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(lychrel_s2 src/lychrel_s2.cpp)
set_target_properties(lychrel_s2 PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
