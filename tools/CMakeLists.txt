cmake_minimum_required(VERSION 3.16)
project(sys4llm_test_tool CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(SystemCLanauge REQUIRED)
find_package(Tthreads REQUIRED)
set(SYSTEMC_HOME $ENV{SYSTEMC_HOME})
set(inc 
    ${CMAKE_SOURCE_DIR}/inc 
    ${SYSTEMC_HOME}/include
)
set(src 
    ${CMAKE_SOURCE_DIR}/src
)


# executable for each test
add_executable(test_array
    test_array.cpp
)
target_include_directories( test_array
    PRIVATE
    ${inc}
    ${TTHREADS_INCLUDE_DIRS}
)
target_link_directories( test_array
    ${SYSTEMC_HOME}/lib-linux64
)
target_link_libraries(test_array 
    PRIVATE
    systemc
)