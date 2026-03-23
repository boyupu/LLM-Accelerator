# Core Library for CBI Simulator

# Include directories for the core library
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/ArrayUnit
)

# Add all source files for the core library
# VectorOp.cpp is not a template, so it needs to be compiled.
# VectorUnit.cpp is a template and is included directly in the test file,
# but we can list it here for completeness, though it won't be compiled into the library directly.
# ArrayUnit.cpp and ArrayOp.cpp have explicit template instantiations for float,
# so they are compiled into the library directly.
set(CORE_SOURCES
    VectorUnit/VectorOp.cpp
    VectorUnit/VectorUnit.cpp
    ArrayUnit/ArrayOp.cpp
    ArrayUnit/ArrayUnit.cpp
)

# Create the core library
add_library(core_lib ${CORE_SOURCES})

# Public include directories for targets linking against core_lib
target_include_directories(core_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/ArrayUnit
    ${CMAKE_CURRENT_SOURCE_DIR}/VectorUnit
)

message(STATUS "Core library 'core_lib' created.")
