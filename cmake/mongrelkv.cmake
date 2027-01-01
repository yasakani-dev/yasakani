# SPDX-License-Identifier: Apache-2.0
# Canonical MongrelKV single-header C11 codec + fail-closed C++ staging library.
# Consumes <mongrelkv.h> directly with ZERO duplicated wire codec code and ZERO hardcoded local paths.

enable_language(C)

set(MONGRELKV_INCLUDE_DIR "" CACHE PATH "Directory containing canonical mongrelkv.h (from VisorCraft/MongrelKV c/)")

if(NOT MONGRELKV_INCLUDE_DIR)
  if(DEFINED ENV{MONGRELKV_INCLUDE_DIR} AND EXISTS "$ENV{MONGRELKV_INCLUDE_DIR}/mongrelkv.h")
    set(MONGRELKV_INCLUDE_DIR "$ENV{MONGRELKV_INCLUDE_DIR}")
  elseif(EXISTS "${CMAKE_SOURCE_DIR}/../mongrelkv/c/mongrelkv.h")
    get_filename_component(MONGRELKV_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/../mongrelkv/c" ABSOLUTE)
  elseif(EXISTS "${CMAKE_SOURCE_DIR}/third_party/mongrelkv/c/mongrelkv.h")
    set(MONGRELKV_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/mongrelkv/c")
  endif()
endif()

if(NOT MONGRELKV_INCLUDE_DIR OR NOT EXISTS "${MONGRELKV_INCLUDE_DIR}/mongrelkv.h")
  include(FetchContent)
  FetchContent_Declare(
    mongrelkv
    GIT_REPOSITORY https://github.com/visorcraft/MongrelKV.git
    GIT_TAG v1.0.0
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(mongrelkv)
  if(EXISTS "${mongrelkv_SOURCE_DIR}/c/mongrelkv.h")
    set(MONGRELKV_INCLUDE_DIR "${mongrelkv_SOURCE_DIR}/c")
  endif()
endif()

if(NOT MONGRELKV_INCLUDE_DIR OR NOT EXISTS "${MONGRELKV_INCLUDE_DIR}/mongrelkv.h")
  message(FATAL_ERROR
    "Could not locate canonical mongrelkv.h.\n"
    "Pass -DMONGRELKV_INCLUDE_DIR=/path/to/mongrelkv/c or set MONGRELKV_INCLUDE_DIR in the environment "
    "(or place a sibling checkout at ../mongrelkv/c).")
endif()

message(STATUS "MongrelKV canonical header: ${MONGRELKV_INCLUDE_DIR}/mongrelkv.h")

add_library(mongrelkv_codec STATIC "${CMAKE_SOURCE_DIR}/src/core/mongrelkv_codec.c")
set_target_properties(mongrelkv_codec PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(mongrelkv_codec SYSTEM PUBLIC "${MONGRELKV_INCLUDE_DIR}")
if(MSVC)
  target_compile_options(mongrelkv_codec PRIVATE /W4 /WX /utf-8)
else()
  target_compile_options(mongrelkv_codec PRIVATE -Wall -Wextra -Werror)
endif()

add_library(mongrelkv_core STATIC "${CMAKE_SOURCE_DIR}/src/core/mongrelkv.cpp")
set_target_properties(mongrelkv_core PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(mongrelkv_core PUBLIC "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/third_party")
target_link_libraries(mongrelkv_core PUBLIC mongrelkv_codec)
if(MSVC)
  target_compile_options(mongrelkv_core PRIVATE /W4 /WX /utf-8)
else()
  target_compile_options(mongrelkv_core PRIVATE -Wall -Wextra -Werror)
endif()
