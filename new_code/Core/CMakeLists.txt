# Core Library for CBI Simulator

# Include directories for the core library
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/ArrayUnit
    ${CMAKE_CURRENT_SOURCE_DIR}/DMA
)

# Add all source files for the core library
set(CORE_SOURCES
    VectorUnit/VectorOp.cpp
    VectorUnit/VectorUnit.cpp
    ArrayUnit/ArrayOp.cpp
    ArrayUnit/ArrayUnit.cpp
    DMA/DMA.cpp
)

# Create the core library
add_library(core_lib ${CORE_SOURCES})

# Public include directories for targets linking against core_lib
target_include_directories(core_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/ArrayUnit
    ${CMAKE_CURRENT_SOURCE_DIR}/VectorUnit
    ${CMAKE_CURRENT_SOURCE_DIR}/DMA
)

# SC_INCLUDE_DYNAMIC_PROCESSES required for sc_spawn in DMA
target_compile_definitions(core_lib PUBLIC SC_INCLUDE_DYNAMIC_PROCESSES)

message(STATUS "Core library 'core_lib' created (Array + Vector + DMA).")
