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

# The checkers (tests/cpp/) and experiments (tools/experiments/): one standalone
# program per file.
file(GLOB BIRCH_PROGRAMS CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/*.cpp
     ${CMAKE_CURRENT_SOURCE_DIR}/tools/experiments/*.cpp)
foreach(src ${BIRCH_PROGRAMS})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} ${src})
  target_include_directories(${name} PRIVATE tests/cpp)
  target_link_libraries(${name} PRIVATE birch Threads::Threads)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
  endif()
endforeach()

# The Python bindings, into python/_ext/ in the source tree (`pip install -e .`
# then maps python/ to the package `birch`, pyproject.toml).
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
  # name:source, each module into python/_ext/.
  foreach(pair _core:core _env:env _client:client _nn:nn)
    string(REPLACE ":" ";" pair ${pair})
    list(GET pair 0 name)
    list(GET pair 1 source)
    pybind11_add_module(${name} python/_ext/${source}.cpp)
    target_link_libraries(${name} PRIVATE birch)
    set_target_properties(${name} PROPERTIES
                          LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/_ext)
  endforeach()
  if(OpenMP_CXX_FOUND)
    target_link_libraries(_env PRIVATE OpenMP::OpenMP_CXX)
  endif()
  # The torch-free net (src/net.hpp) for pkmn.ai's bundle (python/arena/):
  # Accelerate's GEMMs and GCD's threads on Apple; elsewhere Eigen's GEMMs
  # if Eigen is found, and OpenMP's threads.
  pybind11_add_module(_net python/_ext/net.cpp)
  target_link_libraries(_net PRIVATE birch)
  set_target_properties(_net PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/_ext)
  if(APPLE)
    target_link_libraries(_net PRIVATE "-framework Accelerate")
  else()
    find_package(Eigen3 3.3 QUIET NO_MODULE)
    if(Eigen3_FOUND)
      target_link_libraries(_net PRIVATE Eigen3::Eigen)
    endif()
    if(OpenMP_CXX_FOUND)
      target_link_libraries(_net PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endif()
else()
  message(WARNING "pybind11 not found; the Python modules won't build")
endif()
