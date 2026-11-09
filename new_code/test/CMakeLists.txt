# Comprehensive Test Configuration for NoCSim
# This CMakeLists.txt builds a single comprehensive test executable

# Use portable include paths relative to the build directory
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../NoC_sim
    ${CMAKE_CURRENT_SOURCE_DIR}/../utils
    ${CMAKE_CURRENT_SOURCE_DIR}/../buffer_shared_ptr
    ${CMAKE_CURRENT_SOURCE_DIR}/../fifo_shared_ptr
    ${CMAKE_CURRENT_SOURCE_DIR}/../Core/VectorUnit
    ${CMAKE_CURRENT_SOURCE_DIR}/../Core/ArrayUnit
)

# Find pthread (required by SystemC on Linux)
find_package(Threads REQUIRED)

# Single comprehensive test executable for NoCSim (consolidates all test types)
add_executable(test_noc test_noc.cpp)

# Link all required libraries:
# - noc_sim_lib: Contains NoCSim implementation
# - utils_lib: Provides buffer and fifo utilities  
# - SystemC: Core SystemC library
# - Threads: Required by SystemC on Linux
target_link_libraries(test_noc 
    noc_sim_lib 
    utils_lib 
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)

# Essential compile definitions
target_compile_definitions(test_noc PRIVATE
    -DSYSTEMC_DISABLE_COPYRIGHT_MESSAGE
    -DSC_INCLUDE_DYNAMIC_PROCESSES
)

# Output directory for the test executable
set_target_properties(test_noc PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Vector unit test
add_executable(test_vec test_vec.cpp)
target_link_libraries(test_vec
    core_lib
    utils_lib
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)
target_compile_definitions(test_vec PRIVATE
    SC_INCLUDE_DYNAMIC_PROCESSES
)
set_target_properties(test_vec PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Array unit test
add_executable(test_array test_array.cpp)
target_include_directories(test_array PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../Core/ArrayUnit
)
target_link_libraries(test_array
    core_lib
    utils_lib
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)
target_compile_definitions(test_array PRIVATE
    SC_INCLUDE_DYNAMIC_PROCESSES
)
set_target_properties(test_array PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# DMA test
add_executable(test_dma test_dma.cpp)
target_include_directories(test_dma PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../Core/DMA
)
target_link_libraries(test_dma
    core_lib
    utils_lib
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)
target_compile_definitions(test_dma PRIVATE
    SC_INCLUDE_DYNAMIC_PROCESSES
)
set_target_properties(test_dma PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
add_custom_target(run_all_tests
    COMMAND test_noc all
    DEPENDS test_noc
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    COMMENT "Running all NoCSim test suites..."
)

# Core integration test (wires MainCtrl + ArrayUnit + VectorUnit + DMA + DRAMSim + Router)
add_executable(test_core test_core.cpp)
target_link_libraries(test_core
    core_lib
    dram_sim_lib
    router_lib
    utils_lib
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)
target_compile_definitions(test_core PRIVATE
    SC_INCLUDE_DYNAMIC_PROCESSES
)
set_target_properties(test_core PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# MainCtrl scheduling / hazard-detection test
add_executable(test_mainctrl test_mainctrl.cpp)
target_include_directories(test_mainctrl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../Core/MainCtrl
    ${CMAKE_CURRENT_SOURCE_DIR}/../Core/MainCtrl/Decoder
)
target_link_libraries(test_mainctrl
    core_lib
    noc_sim_lib
    utils_lib
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)
target_compile_definitions(test_mainctrl PRIVATE
    SC_INCLUDE_DYNAMIC_PROCESSES
)
set_target_properties(test_mainctrl PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# -----------------------------------------------------------------------
# DRAM Simulator test
# -----------------------------------------------------------------------
add_executable(test_dram test_dram.cpp)

target_include_directories(test_dram PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${SYSTEMC_INCLUDE_DIR}
)

target_compile_definitions(test_dram PRIVATE
    SC_INCLUDE_DYNAMIC_PROCESSES
    DRAM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../DRAM_sim/DRAM_data/test_dram"
)

target_link_libraries(test_dram
    dram_sim_lib
    utils_lib
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)

set_target_properties(test_dram PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# -----------------------------------------------------------------------
# Router unit test
# -----------------------------------------------------------------------
add_executable(test_shared_dram test_shared_dram.cpp)
target_link_libraries(test_shared_dram PRIVATE dram_sim_lib)
set_target_properties(test_shared_dram PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(test_router test_router.cpp)

target_include_directories(test_router PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../NoC_sim
    ${SYSTEMC_INCLUDE_DIR}
)

target_compile_definitions(test_router PRIVATE
    SC_INCLUDE_DYNAMIC_PROCESSES
)

target_link_libraries(test_router
    router_lib
    utils_lib
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)

set_target_properties(test_router PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

add_custom_target(run_basic_tests
    COMMAND test_noc basic
    DEPENDS test_noc
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    COMMENT "Running basic NoCSim tests..."
)

add_custom_target(run_payload_tests
    COMMAND test_noc payload
    DEPENDS test_noc
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    COMMENT "Running payload size tests..."
)

add_custom_target(run_float_tests
    COMMAND test_noc float
    DEPENDS test_noc
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    COMMENT "Running float payload tests..."
)

add_custom_target(run_stress_tests
    COMMAND test_noc stress
    DEPENDS test_noc
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    COMMENT "Running stress tests..."
)

# Print test configuration
message(STATUS "Comprehensive NoCSim test will be built as ${CMAKE_BINARY_DIR}/bin/test_noc")
message(STATUS "Available test suites: all, basic, payload, float, stress")
# Deterministic cycle timing, congestion reservations, and ejection backpressure.
add_executable(test_noc_timing test_noc_timing.cpp)
target_link_libraries(test_noc_timing PRIVATE noc_sim_lib ${SYSTEMC_LIBRARY})
set_target_properties(test_noc_timing PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
