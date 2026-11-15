# Cross-compiling the release binary for Windows with llvm-mingw
# (https://github.com/mstorsjo/llvm-mingw), draft 2026-11-09:
#
#   cmake -S . -B build-win -DCMAKE_TOOLCHAIN_FILE=tools/release/mingw-w64.cmake \
#         -DLLVM_MINGW=~/toolchains/llvm-mingw-... -DOPENSSL_ROOT_DIR=~/toolchains/openssl-win64 \
#         [-DMINGW_ARCH=aarch64]
#   cmake --build build-win --target pilot
#
# OpenSSL is a static mingw64 build (no-shared no-zlib no-zstd no-brotli).
# The result links statically (libc++, winpthread), so pilot.exe needs only
# Windows' own DLLs.
set(CMAKE_SYSTEM_NAME Windows)
if(NOT MINGW_ARCH)
  set(MINGW_ARCH x86_64)
endif()
set(CMAKE_SYSTEM_PROCESSOR ${MINGW_ARCH})
set(CMAKE_C_COMPILER ${LLVM_MINGW}/bin/${MINGW_ARCH}-w64-mingw32-clang)
set(CMAKE_CXX_COMPILER ${LLVM_MINGW}/bin/${MINGW_ARCH}-w64-mingw32-clang++)
set(CMAKE_RC_COMPILER ${LLVM_MINGW}/bin/${MINGW_ARCH}-w64-mingw32-windres)
set(CMAKE_FIND_ROOT_PATH ${LLVM_MINGW}/${MINGW_ARCH}-w64-mingw32 ${OPENSSL_ROOT_DIR})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(OPENSSL_USE_STATIC_LIBS TRUE)
set(CMAKE_EXE_LINKER_FLAGS_INIT "-static")
# hoenn's structs assume the GCC bitfield layout (its sizeof static_asserts);
# MinGW defaults to MSVC's. No Windows struct pilot uses has bitfields.
set(CMAKE_CXX_FLAGS_INIT "-mno-ms-bitfields")
