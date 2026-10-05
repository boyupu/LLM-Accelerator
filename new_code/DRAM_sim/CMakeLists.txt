# DRAM Simulator Library

find_package(Threads REQUIRED)

add_library(dram_sim_lib STATIC
    DataManager.cpp
    DRAMSim.cpp
)

# Include the project root so headers can be found as "DRAM_sim/Foo.h", "utils/Bar.h"
target_include_directories(dram_sim_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${SYSTEMC_INCLUDE_DIR}
)

target_link_libraries(dram_sim_lib PUBLIC
    utils_lib
    ${SYSTEMC_LIBRARY}
    Threads::Threads
)

target_compile_features(dram_sim_lib PUBLIC cxx_std_17)
