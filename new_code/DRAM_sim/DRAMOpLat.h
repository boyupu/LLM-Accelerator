#ifndef LLM_SIM_DRAM_OP_LAT_H
#define LLM_SIM_DRAM_OP_LAT_H

#include <iostream>
#include <vector>
#include <string>
// #include <yaml-cpp/yaml.h>
#include "dram_utils.h"
#include "dram_params.h"

/*
    This code is used for calculating latency of DRAM accessing operation
    which does not include queuing and arbitrating latency
*/


class DRAMOPLat {
    public:
        DRAMOPLat(); // default constructor using dram_params.h constants
        DRAMOPLat(const std::string& config_file_path);
        // user APIs
        uint64_t get_latency(uint64_t addr, int size, bool is_read) const;
    private:
        const std::string config_file_path_;
        // parameters for estimating latency
        int nCCDL_;
        int nCCDS_;
        int nRFC_;
        int nRCD_;
        int nCL_;
        int nRP_;
        int nRC_;
        int nRAS_;
        std::string addr_mapping_;
        // helper functions
        uint64_t addr_mapping_latency() const;
};
#endif // LLM_SIM_DRAM_OP_LAT_H