cmake_minimum_required(VERSION 3.21)
project(birch LANGUAGES CXX)

# hoenn, the header-only engine, as its own INTERFACE target.
set(HOENN_DIR $ENV{HOME}/hoenn CACHE PATH "The hoenn checkout")
add_subdirectory(${HOENN_DIR} ${CMAKE_CURRENT_BINARY_DIR}/hoenn EXCLUDE_FROM_ALL)

set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(birch INTERFACE)
target_include_directories(birch INTERFACE src)
target_link_libraries(birch INTERFACE hoenn)
target_compile_options(birch INTERFACE -Wall -Wextra -Wpedantic)

find_package(Threads REQUIRED)
find_package(OpenMP)

# The checkers (tests/cpp/) and experiments (experiments/): one standalone
# program per file. Not built by pip, which only wants the bindings.
if(NOT SKBUILD)
  file(GLOB BIRCH_PROGRAMS CONFIGURE_DEPENDS
       ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/*.cpp
       ${CMAKE_CURRENT_SOURCE_DIR}/experiments/*.cpp)
  foreach(src ${BIRCH_PROGRAMS})
    get_filename_component(name ${src} NAME_WE)
    add_executable(${name} ${src})
    target_include_directories(${name} PRIVATE tests/cpp)
    target_link_libraries(${name} PRIVATE birch Threads::Threads)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endforeach()
endif()

# The Python bindings: into birch/_ext/ in the source tree for a plain CMake
# build, installed there by pip (scikit-build-core, pyproject.toml).
find_package(Python 3 COMPONENTS Interpreter Development.Module)
if(Python_FOUND)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
                  ERROR_QUIET)
endif()
# No LTO: pybind11 turns on -flto=auto, which runs a job per core.
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
find_package(pybind11 CONFIG)
if(pybind11_FOUND)
  foreach(name birch_env birch_client birch_teams)
    pybind11_add_module(${name} birch/_ext/${name}.cpp)
    target_link_libraries(${name} PRIVATE birch)
    if(SKBUILD)
      install(TARGETS ${name} LIBRARY DESTINATION birch/_ext)
    else()
      set_target_properties(${name} PROPERTIES
                            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/birch/_ext)
    endif()
  endforeach()
  if(OpenMP_CXX_FOUND)
    target_link_libraries(birch_env PRIVATE OpenMP::OpenMP_CXX)
  endif()
else()
  message(WARNING "pybind11 not found; birch_env, birch_client and birch_teams won't build")
endif()
