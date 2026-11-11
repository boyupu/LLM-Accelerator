#ifndef LLM_SIM_DRAM_PARAMS_H
#define LLM_SIM_DRAM_PARAMS_H

#include <iostream>
#include <cstdint>
#include <string>

namespace LLM_SIM_DRAM {
    // Four-core MLP platform: decimal 25.6 GB/s total, not per core.
    constexpr uint64_t MLP_DRAM_BASE_CYCLES = 50;
    constexpr uint64_t MLP_DRAM_TRANSFER_BYTES = 128;
    constexpr uint64_t MLP_DRAM_TRANSFER_CYCLES = 5;
    const int NUM_SRC = 2;

    // DRAM parameters
    const int nCCDL = 4; // CAS-to-CAS delay in cycles
    const int nCCDS = 4; // CAS-to-CAS delay for same bank in cycles
    const int nRFC = 110; // Refresh cycle time in cycles
    const int nRCD = 8; // RAS to CAS delay in cycles
    const int nCL = 7; // CAS latency in cycles
    const int nRP = 4; // Row precharge time in cycles
    const int nRC = 14; // Row cycle time in cycles
    const int nRAS = 11; // Row active time in cycles
    
    // address mapping scheme, e.g., RoBaRaCoCh: row-bank-rank-column-channel interleaving; RoRaBaCoCh: row-rank-bank-column-channel interleaving

    inline std::string addr_mapping = "RoBaRaCoCh"; // address mapping scheme, e.g., RoBaRaCoCh: row-bank-rank-column-channel interleaving; RoRaBaCoCh: row-rank-bank-column-channel interleaving
    const int DRAM_DATA_RATE = 3200; // in MT/s, e.g., 3200 for DDR4-3200
    const int DRAM_BUS_WIDTH = 64; // in bits
    const int DRAM_BUS_BANDWIDTH = 64; // elements transferred per cycle (for latency calculation)

    // memory system parameters
    const int CHANNEL_WIDTH = 1024;
    const int RANK = 1;
    const int BANK = 4;
    const int ROW = 65536;
    const int COL = 16;
    const int CHANNEL = 4;

    // DRAMPri parameters
    const std::string READ_RAM_POLICY = "round_robin";
    const std::string WRITE_RAM_POLICY = "round_robin";

}

#endif
