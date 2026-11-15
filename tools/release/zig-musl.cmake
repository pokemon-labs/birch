# Building the release binary for Linux as one fully static musl executable
# with zig (no glibc version, no libssl, no libstdc++ needed at run time):
#
#   cmake -S . -B build-linux -DCMAKE_TOOLCHAIN_FILE=tools/release/zig-musl.cmake \
#         -DZIG_WRAP=~/toolchains/zigwrap -DOPENSSL_ROOT_DIR=~/toolchains/openssl-musl-x86_64 \
#         [-DZIG_ARCH=aarch64] -DBIRCH_NET=<weights>
#   cmake --build build-linux --target pilot
#
# ZIG_WRAP holds one-line scripts `<arch>-linux-musl-cc` / `-c++` (exec zig cc
# / c++ -target <arch>-linux-musl "$@"), `zig-ar` and `zig-ranlib`, since
# CMake wants a compiler path without arguments. OpenSSL is a static build
# with the same wrappers (no-shared no-zlib no-zstd no-brotli no-engine).
# CA certificates come from the host's usual bundle paths (src/net/conn.hpp).
set(CMAKE_SYSTEM_NAME Linux)
if(NOT ZIG_ARCH)
  set(ZIG_ARCH x86_64)
endif()
set(CMAKE_SYSTEM_PROCESSOR ${ZIG_ARCH})
set(CMAKE_C_COMPILER ${ZIG_WRAP}/${ZIG_ARCH}-linux-musl-cc)
set(CMAKE_CXX_COMPILER ${ZIG_WRAP}/${ZIG_ARCH}-linux-musl-c++)
set(CMAKE_AR ${ZIG_WRAP}/zig-ar)
set(CMAKE_RANLIB ${ZIG_WRAP}/zig-ranlib)
set(CMAKE_FIND_ROOT_PATH ${OPENSSL_ROOT_DIR})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(OPENSSL_USE_STATIC_LIBS TRUE)
set(CMAKE_EXE_LINKER_FLAGS_INIT "-static")
