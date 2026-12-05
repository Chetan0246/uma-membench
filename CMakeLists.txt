cmake_minimum_required(VERSION 3.20)
project(uma_membench
        VERSION 0.1.0
        DESCRIPTION "Reproducible unified-memory characterization suite"
        LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(UMB_BUILD_TESTS   "Build the unit/smoke test suite"      ON)
option(UMB_ENABLE_VULKAN "Enable the Vulkan GPU backend if the toolchain exists" ON)
set(UMB_MARCH "x86-64-v3" CACHE STRING
    "Explicit -march value. 'native' is rejected on purpose: it is not reproducible
     and on this CPU family GCC maps it to znver4 instead of znver5.")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Compiler flags: explicit, recorded, reproducible
# ---------------------------------------------------------------------------
if(UMB_MARCH STREQUAL "native")
  message(FATAL_ERROR
    "UMB_MARCH=native is not allowed. Pin a concrete target (e.g. znver4, znver5, "
    "x86-64-v3) so results are attributable. See docs/environment_report.md §6.")
endif()

# A list, not a string: a space-containing string becomes a single (broken) argv entry.
# -O3 is applied to the engine regardless of CMAKE_BUILD_TYPE: the measurement loops
# must be compiled the same way on every machine, and at -O2 GCC's "very-cheap" cost
# model declines to vectorize the streaming loops, which would make the benchmark
# measure codegen rather than memory. The value is recorded in every result file.
set(UMB_COMPILE_FLAGS -O3 -march=${UMB_MARCH} -Wall -Wextra -Wpedantic)
set(UMB_BUILD_FLAGS "")
string(JOIN " " UMB_BUILD_FLAGS ${UMB_COMPILE_FLAGS})

# ---------------------------------------------------------------------------
# Optional GPU backend discovery (build-level gate #1)
# ---------------------------------------------------------------------------
set(UMB_HAVE_VULKAN 0)
set(UMB_VULKAN_TARGET "")
set(UMB_GLSLC_EXECUTABLE "UMB_GLSLC_EXECUTABLE-NOTFOUND" CACHE FILEPATH
    "glslc binary used to compile GLSL compute shaders to SPIR-V")
set(UMB_GLSLC_PATH "")
if(UMB_ENABLE_VULKAN)
  find_package(Vulkan QUIET)
  find_program(UMB_GLSLC_EXECUTABLE NAMES glslc)
  if(Vulkan_FOUND AND UMB_GLSLC_EXECUTABLE)
    set(UMB_HAVE_VULKAN 1)
    set(UMB_VULKAN_TARGET Vulkan::Vulkan)
    set(UMB_GLSLC_PATH "${UMB_GLSLC_EXECUTABLE}")
    message(STATUS "Vulkan backend: ENABLED (loader ${Vulkan_VERSION}, shader compiler ${UMB_GLSLC_PATH})")
  else()
    message(STATUS "Vulkan backend: DISABLED (loader found='${Vulkan_FOUND}', glslc found='${UMB_GLSLC_EXECUTABLE}')")
  endif()
else()
  message(STATUS "Vulkan backend: DISABLED by UMB_ENABLE_VULKAN=OFF")
endif()

# ---------------------------------------------------------------------------
# Build metadata header (everything an experiment must record)
# ---------------------------------------------------------------------------
set(UMB_COMPILER_STRING "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
if(UMB_HAVE_VULKAN)
  set(UMB_HAVE_VULKAN_BOOL "true")
else()
  set(UMB_HAVE_VULKAN_BOOL "false")
endif()
if(NOT UMB_GLSLC_PATH)
  set(UMB_GLSLC_PATH "none")
endif()
configure_file(cmake/version.h.in ${CMAKE_CURRENT_BINARY_DIR}/gen/umembench/version.h @ONLY)

# ---------------------------------------------------------------------------
# Core library = everything except main()
# ---------------------------------------------------------------------------
add_library(umembench_core STATIC
  src/types.cpp
  src/config.cpp
  src/hardware.cpp
  src/timing.cpp
  src/workload.cpp
  src/stats.cpp
  src/serialize.cpp
  src/runner.cpp
  src/cli.cpp
  src/thermal.cpp
  src/affinity.cpp
  src/vulkan_common.cpp
  src/contention.cpp
  src/kv/kv_model.cpp
  src/kv/kv_math.cpp
  src/kv/kv_ops.cpp
  src/kv/kv_profile.cpp
  src/kv/kv_experiment.cpp
  src/kv/kv_sweep.cpp
  src/kv/kv_vulkan.cpp
  src/kv/json_lite.cpp
  src/backends/cpu_backend.cpp
  src/backends/vulkan_backend.cpp
  src/backends/factory.cpp
)
target_include_directories(umembench_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/gen
)
target_compile_options(umembench_core PUBLIC ${UMB_COMPILE_FLAGS})
target_compile_definitions(umembench_core PUBLIC UMB_HAVE_VULKAN=${UMB_HAVE_VULKAN})
target_link_libraries(umembench_core PUBLIC Threads::Threads)

find_package(Threads REQUIRED)

if(UMB_HAVE_VULKAN)
  target_link_libraries(umembench_core PRIVATE Vulkan::Vulkan)
  # Compile the compute shader to SPIR-V and emit it as a C array include.
  # glslc -mfmt=c avoids any external xxd/embedding script.
  set(UMB_SHADER_INC_DIR ${CMAKE_CURRENT_BINARY_DIR}/gen/shader)
  set(UMB_SHADER_INCS "")
  foreach(shader memtouch memtouch_random noop
               kv_scan kv_scoring kv_gather kv_compact kv_quant)
    add_custom_command(
      OUTPUT ${UMB_SHADER_INC_DIR}/${shader}_spirv.inc
      COMMAND ${CMAKE_COMMAND} -E make_directory ${UMB_SHADER_INC_DIR}
      COMMAND ${UMB_GLSLC_PATH} --target-env=vulkan1.1 -O -mfmt=c
              -o ${UMB_SHADER_INC_DIR}/${shader}_spirv.inc
              ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp
      COMMENT "glslc: shaders/${shader}.comp -> ${shader}_spirv.inc"
      VERBATIM)
    list(APPEND UMB_SHADER_INCS ${UMB_SHADER_INC_DIR}/${shader}_spirv.inc)
  endforeach()
  add_custom_target(umb_shaders DEPENDS ${UMB_SHADER_INCS})
  add_dependencies(umembench_core umb_shaders)
  target_include_directories(umembench_core PRIVATE ${UMB_SHADER_INC_DIR})
endif()

# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------
add_executable(uma-bench src/main.cpp)
target_link_libraries(uma-bench PRIVATE umembench_core)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(UMB_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Python analysis tooling presence (never fatal)
# ---------------------------------------------------------------------------
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  message(STATUS "Python analysis: ${Python3_EXECUTABLE} (${Python3_VERSION})")
else()
  message(STATUS "Python analysis: NOT FOUND (C++ part is unaffected)")
endif()

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS uma-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES experiments/cpu_baseline.conf examples/README.md
        DESTINATION ${CMAKE_INSTALL_DATADIR}/uma-membench)
