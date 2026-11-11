cmake_minimum_required(VERSION 3.10)
project(CBI_Simulator)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Compiler flags
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# Default to Release build
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Find SystemC (支持多個可能的安裝路徑)
find_path(SYSTEMC_INCLUDE_DIR systemc.h PATHS 
    /home/nidhogg/systemc/include
    /home/nidhogg/systemc-3.0.0/include
    /usr/local/systemc/include 
    /usr/local/include 
    /usr/include
)

find_library(SYSTEMC_LIBRARY systemc PATHS 
    /home/nidhogg/systemc/lib
    /home/nidhogg/systemc-3.0.0/lib-linux64
    /usr/local/systemc/lib 
    /usr/local/lib 
    /usr/lib
)

# Check SystemC availability
if(SYSTEMC_INCLUDE_DIR AND SYSTEMC_LIBRARY)
    message(STATUS "Found SystemC include directory: ${SYSTEMC_INCLUDE_DIR}")
    message(STATUS "Found SystemC library: ${SYSTEMC_LIBRARY}")
    set(SYSTEMC_FOUND TRUE)
else()
    message(FATAL_ERROR "SystemC not found! Please install SystemC or check paths.")
endif()

# Global include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${SYSTEMC_INCLUDE_DIR}
    utils
)

# === Core Components ===
# Utils library (基礎工具類)
add_subdirectory(utils)

# NoC Simulator
add_subdirectory(NoC_sim)

# Core library (如果有的話)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Core/CMakeLists.txt")
    add_subdirectory(Core)
endif()

# DRAM Simulator (如果有的話)  
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/DRAM_sim/CMakeLists.txt")
    add_subdirectory(DRAM_sim)
endif()

# === Testing ===
add_subdirectory(test)

find_package(Threads REQUIRED)
add_executable(run_mlp examples/mlp/run_mlp.cpp)
target_link_libraries(run_mlp PRIVATE core_lib Threads::Threads)
target_compile_definitions(run_mlp PRIVATE
    MLP_EXAMPLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples/mlp")
set_target_properties(run_mlp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(run_mlp_4core_noc examples/mlp_4core_noc/run_mlp_4core_noc.cpp)
target_link_libraries(run_mlp_4core_noc PRIVATE core_lib noc_sim_lib Threads::Threads)
target_compile_definitions(run_mlp_4core_noc PRIVATE
    MLP_EXAMPLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples/mlp_4core_noc")
set_target_properties(run_mlp_4core_noc PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(run_cnn examples/cnn/run_cnn.cpp)
target_link_libraries(run_cnn PRIVATE core_lib Threads::Threads)
target_compile_definitions(run_cnn PRIVATE
    CNN_EXAMPLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../model/cnn_64_64_3_conv3_16")
set_target_properties(run_cnn PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(run_attention examples/attention/run_attention.cpp)
target_link_libraries(run_attention PRIVATE core_lib Threads::Threads)
target_compile_definitions(run_attention PRIVATE
    ATTENTION_EXAMPLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../model/transformer_attention_16_32")
set_target_properties(run_attention PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(run_transformer_block examples/transformer/run_block.cpp)
target_link_libraries(run_transformer_block PRIVATE core_lib Threads::Threads)
target_compile_definitions(run_transformer_block PRIVATE
    BLOCK_MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../model/transformer_block_32_64_16")
set_target_properties(run_transformer_block PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(run_weight_reuse examples/transformer/run_weight_reuse.cpp)
target_link_libraries(run_weight_reuse PRIVATE core_lib Threads::Threads)
target_compile_definitions(run_weight_reuse PRIVATE
    REUSE_MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../model/qkv_weight_reuse_32_96_8")
set_target_properties(run_weight_reuse PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(run_full_transformer examples/transformer/run_full.cpp)
target_link_libraries(run_full_transformer PRIVATE core_lib Threads::Threads)
target_compile_definitions(run_full_transformer PRIVATE
    FULL_MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../model/full_transformer_2l_4h_32d"
    FULL_HISTORY_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../history.txt")
set_target_properties(run_full_transformer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(run_qkv examples/transformer/run_qkv.cpp)
target_link_libraries(run_qkv PRIVATE core_lib Threads::Threads)
set_target_properties(run_qkv PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# === Print configuration summary ===
message(STATUS "===============================================")
message(STATUS "Configuration Summary:")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  SystemC found: ${SYSTEMC_FOUND}")
message(STATUS "  SystemC include: ${SYSTEMC_INCLUDE_DIR}")
message(STATUS "  SystemC library: ${SYSTEMC_LIBRARY}")
message(STATUS "===============================================")

# === Installation (optional) ===
# Install headers for external use
install(DIRECTORY NoC_sim/ DESTINATION include/NoC_sim
    FILES_MATCHING PATTERN "*.h")
install(DIRECTORY utils/ DESTINATION include/utils  
    FILES_MATCHING PATTERN "*.h")


# 4-core MLP runner
add_executable(run_mlp_4core examples/multi_core/run_mlp_4core.cpp)

target_link_libraries(run_mlp_4core PRIVATE
    core_lib
    Threads::Threads
)

target_compile_definitions(run_mlp_4core PRIVATE
    MLP_EXAMPLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples/multi_core"
)

set_target_properties(run_mlp_4core PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
