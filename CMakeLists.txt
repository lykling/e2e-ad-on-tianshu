cmake_minimum_required(VERSION 3.24)
project(e2e_ad_on_tianshu VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# TIANSHU as a sibling subproject. The framework has no install() rules yet,
# so this repo consumes the source tree directly; when tianshu grows
# find_package() support, switch to it. EXCLUDE_FROM_ALL keeps tianshu's own
# tests/examples/cli out of the default build — linking the `tianshu` target
# builds only the library and its private LZ4/ZSTD dependencies.
set(TIANSHU_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../tianshu"
    CACHE PATH "Path to the tianshu checkout")
if(NOT EXISTS "${TIANSHU_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "tianshu checkout not found under '${TIANSHU_SOURCE_DIR}' "
                      "(set -DTIANSHU_SOURCE_DIR=/path/to/tianshu)")
endif()

# Slim integration: message-format backends and cross-machine transport are
# off; this app uses POD messages and in-process flows only.
# NOTE: TIANSHU_BUILD_TESTS stays ON because tianshu's root CMakeLists adds
# its tests/ subdirectory unconditionally and tests/CMakeLists.txt needs
# include(GoogleTest); EXCLUDE_FROM_ALL below keeps those targets out of
# the default build. When tianshu gates tests/examples behind options
# (or grows find_package support), flip this to OFF.
set(TIANSHU_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(TIANSHU_WITH_PROTOBUF OFF CACHE BOOL "" FORCE)
set(TIANSHU_WITH_FLATBUFFERS OFF CACHE BOOL "" FORCE)
set(TIANSHU_WITH_ZENOH OFF CACHE BOOL "" FORCE)
set(TIANSHU_WITH_TOML OFF CACHE BOOL "" FORCE)
set(TIANSHU_WITH_YAML OFF CACHE BOOL "" FORCE)
set(TIANSHU_WITH_JSON OFF CACHE BOOL "" FORCE)

add_subdirectory("${TIANSHU_SOURCE_DIR}" _deps/tianshu-build EXCLUDE_FROM_ALL)

add_executable(pilotnet_drive src/flow_app.cc src/pilotnet.cc src/dataset.cc)
target_include_directories(pilotnet_drive PRIVATE src third_party/stb)
target_link_libraries(pilotnet_drive PRIVATE tianshu)

add_executable(fwd_check src/fwd_check.cc src/pilotnet.cc)
target_include_directories(fwd_check PRIVATE src)
target_link_libraries(fwd_check PRIVATE tianshu)
