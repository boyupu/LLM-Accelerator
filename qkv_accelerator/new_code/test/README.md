# Comprehensive NoC Test Suite

This directory contains a consolidated test suite for the NoC (Network on Chip) simulator with shared_ptr support.

## Features

- **Single Consolidated Test**: All test types integrated into one executable (`test_noc`)
- **Portable Paths**: Uses relative paths that work from the build directory
- **Multiple Test Suites**: Supports basic, payload, float, and stress testing
- **Command Line Selection**: Choose which test suite to run via command line arguments

## Test Suites

### 1. Basic Functionality Tests (`basic`)
- Single unicast packet (corner-to-corner)
- Multicast packet (one-to-many)
- Multiple simultaneous packets
- Congestion testing (many-to-one)

### 2. Payload Size Tests (`payload`)
- Progressive payload size testing: 10, 100, 1K, 10K, 50K elements
- Memory allocation testing
- Performance analysis for different packet sizes
- Retry mechanism for injection failures

### 3. Float Payload Tests (`float`)
- Float data type support testing
- Different float payload sizes: 16, 256, 1024 elements
- Floating point calculation verification

### 4. Stress Tests (`stress`)
- Maximum distance communication (corner-to-corner)
- Network saturation (32 simultaneous communications)
- Memory stress testing (large payload allocation)

## Build Instructions

```bash
cd /home/nidhogg/CBI/new_code
mkdir build && cd build
cmake ..
make test_noc -j4
```

## Usage

```bash
# Run all test suites
./test_noc all

# Run specific test suite
./test_noc basic      # Basic functionality tests
./test_noc payload    # Payload size tests
./test_noc float      # Float payload tests  
./test_noc stress     # Stress tests

# Run with default (all suites)
./test_noc
```

## Using CMake Targets

```bash
# Build and run all tests
make run_all_tests

# Build and run specific test suites
make run_basic_tests
make run_payload_tests
make run_float_tests
make run_stress_tests
```

## Test Results

The test suite provides detailed output including:
- Packet injection status
- Packet reception timestamps
- Payload verification (first and last elements)
- Performance metrics for payload tests
- Total packet counts

### Sample Output
```
[SUCCESS] Sent unicast packet from node 0 to node 63
[RESULT-INT] Packet (32 elements) received at node 63 from source 0 at time 550 ns (Total: 1)
[VERIFY] First: 0xdeadbeef, Last: 0xdeadbf0e
```

## Architecture

- **8x8 Mesh Network**: 64 nodes total
- **Buffer Depth**: 4 packets per buffer
- **NoC Lanes**: 8 parallel lanes
- **Shared Pointer Support**: All packets use `std::shared_ptr` for memory management

## Key Features

### Portable Path Design
- All includes use relative paths from build directory
- No hardcoded paths like `../NoC_sim/`
- Works correctly for future project directory changes

### Consolidated Testing
- Single `test_noc.cpp` file replaces multiple individual test files
- Unified build system with single executable
- Old test files backed up with `.old` extension

### Memory Management
- Full `std::shared_ptr` support throughout
- Specialized template classes for buffer/fifo operations
- Automatic memory cleanup

## Files

- `test_noc.cpp`: Main comprehensive test file
- `CMakeLists.txt`: Build configuration with portable paths
- `*.cpp.old`: Backup of previous individual test files
- `README.md`: This documentation

## Troubleshooting

### Build Issues
- Ensure SystemC is installed and `SYSTEMC_ROOT` is set
- Verify C++17 standard support
- Check that all dependencies are built

### Runtime Issues
- Large payload tests may take significant time
- Use appropriate timeout values for stress tests
- Monitor memory usage for ultra-large payload tests

## Development Notes

This consolidated test suite was created to:
1. Simplify the build process (single executable vs multiple)
2. Provide portable paths for project directory flexibility
3. Integrate all test types into one comprehensive suite
4. Support shared_ptr memory management throughout
5. Enable selective test execution via command line arguments