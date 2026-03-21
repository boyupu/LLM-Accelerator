#include "DRAMOpLat.h"

// Default constructor: 直接使用 dram_params.h 中的常數
DRAMOPLat::DRAMOPLat() : config_file_path_("") {
    nCCDL_ = LLM_SIM_DRAM::nCCDL;
    nCCDS_ = LLM_SIM_DRAM::nCCDS;
    nRFC_ = LLM_SIM_DRAM::nRFC;
    nRCD_ = LLM_SIM_DRAM::nRCD;
    nCL_ = LLM_SIM_DRAM::nCL;
    nRP_ = LLM_SIM_DRAM::nRP;
    nRC_ = LLM_SIM_DRAM::nRC;
    nRAS_ = LLM_SIM_DRAM::nRAS;
    addr_mapping_ = LLM_SIM_DRAM::addr_mapping;
    
    std::cout << "DRAM parameters initialized with default values from dram_params.h" << std::endl;
}

// Constructor: 讀取YAML配置文件，如果失敗則使用默認值
DRAMOPLat::DRAMOPLat(const std::string& config_file_path) : config_file_path_(config_file_path) {
    try {
        // 嘗試載入YAML配置文件
        YAML::Node config = YAML::LoadFile(config_file_path);
        
        // 從配置文件讀取參數，如果不存在則使用默認值
        nCCDL_ = config["nCCDL"] ? config["nCCDL"].as<int>() : LLM_SIM_DRAM::nCCDL;
        nCCDS_ = config["nCCDS"] ? config["nCCDS"].as<int>() : LLM_SIM_DRAM::nCCDS;
        nRFC_ = config["nRFC"] ? config["nRFC"].as<int>() : LLM_SIM_DRAM::nRFC;
        nRCD_ = config["nRCD"] ? config["nRCD"].as<int>() : LLM_SIM_DRAM::nRCD;
        nCL_ = config["nCL"] ? config["nCL"].as<int>() : LLM_SIM_DRAM::nCL;
        nRP_ = config["nRP"] ? config["nRP"].as<int>() : LLM_SIM_DRAM::nRP;
        nRC_ = config["nRC"] ? config["nRC"].as<int>() : LLM_SIM_DRAM::nRC;
        nRAS_ = config["nRAS"] ? config["nRAS"].as<int>() : LLM_SIM_DRAM::nRAS;
        addr_mapping_ = config["addr_mapping"] ? config["addr_mapping"].as<std::string>() : LLM_SIM_DRAM::addr_mapping;
        
        std::cout << "DRAM parameters loaded from config file: " << config_file_path << std::endl;
    } catch (const std::exception& e) {
        // 配置文件讀取失敗，使用默認值
        std::cout << "Failed to load config file: " << config_file_path 
                  << ", using default parameters" << std::endl;
        
        nCCDL_ = LLM_SIM_DRAM::nCCDL;
        nCCDS_ = LLM_SIM_DRAM::nCCDS;
        nRFC_ = LLM_SIM_DRAM::nRFC;
        nRCD_ = LLM_SIM_DRAM::nRCD;
        nCL_ = LLM_SIM_DRAM::nCL;
        nRP_ = LLM_SIM_DRAM::nRP;
        nRC_ = LLM_SIM_DRAM::nRC;
        nRAS_ = LLM_SIM_DRAM::nRAS;
        addr_mapping_ = LLM_SIM_DRAM::addr_mapping;
    }
}

// 計算DRAM access latency，考慮row miss情況
uint64_t DRAMOPLat::get_latency(uint64_t addr, int size, bool is_read) const {
    uint64_t total_latency = 0;
    
    // 由於每次access都會遇到row miss，需要進行完整的行操作序列：
    // 1. Row precharge time (nRP_) - 預充電時間
    // 2. RAS to CAS delay (nRCD_) - 行激活到列選擇延遲
    // 3. CAS latency (nCL_) - 列選擇延遲（主要用於讀操作）
    
    total_latency += nRP_;  // Row precharge time
    total_latency += nRCD_; // RAS to CAS delay (row activation)
    
    if (is_read) {
        // 讀操作需要CAS latency
        total_latency += nCL_;
    } else {
        // 寫操作的延遲通常較小，這裡假設為1個cycle
        total_latency += 1;
    }
    
    // 加上地址映射延遲
    total_latency += addr_mapping_latency();
    
    return total_latency;
}

// 計算地址映射所造成的latency
uint64_t DRAMOPLat::addr_mapping_latency() const {
    uint64_t mapping_latency = 0;
    
    // 根據不同的地址映射方案計算延遲
    if (addr_mapping_ == "RoBaRaCoCh") {
        // Row-Bank-Rank-Column-Channel 映射
        // 這種映射對於序列訪問較友好，延遲較低
        mapping_latency = 2; // 基本的地址解析延遲
    } else if (addr_mapping_ == "RoRaBaCoCh") {
        // Row-Rank-Bank-Column-Channel 映射 
        // 這種映射對於平行度較好，但可能增加一些延遲
        mapping_latency = 3;
    } else {
        // 默認映射延遲
        mapping_latency = 2;
    }
    
    return mapping_latency;
}

