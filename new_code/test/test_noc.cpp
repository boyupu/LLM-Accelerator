#include <iostream>
#include <memory>
#include <iomanip>
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include <systemc.h>

// Use relative paths from build directory
#include "NoC_sim/NoC_sim.h"
#include "utils/fifo.h"

// Comprehensive NoC Test Module
SC_MODULE(NoCSim_Testbench) {
    // Clock
    sc_clock clk;
    
    // NoCSim instances (both int and float)
    std::shared_ptr<NoCSim<int>> noc_sim;
    std::shared_ptr<NoCSim<float>> noc_sim_float;
    
    // Input fifos for each node (shared_ptr for better memory management)
    std::shared_ptr<sc_fifo<LLM_SIM_NOC::PacketPtr_t<int>>> input_buffers[64];
    std::shared_ptr<sc_fifo<LLM_SIM_NOC::PacketPtr_t<float>>> input_buffers_float[64];
    
    // Output FIFOs for each node (shared_ptr for better memory management) 
    std::shared_ptr<fifo<LLM_SIM_NOC::PacketPtr_t<int>>> output_fifos[64];
    std::shared_ptr<fifo<LLM_SIM_NOC::PacketPtr_t<float>>> output_fifos_float[64];
    
    // Test selection variables
    bool run_basic_tests = true;
    bool run_payload_tests = true;
    bool run_float_tests = true;
    bool run_stress_tests = true;
    
    // Stimulus generation
    SC_CTOR(NoCSim_Testbench) : clk("clk", 10, SC_NS) {
        // Initialize NoCSim instances
        noc_sim = std::make_shared<NoCSim<int>>("noc_sim_dut");
        noc_sim_float = std::make_shared<NoCSim<float>>("noc_sim_float_dut");
        
        noc_sim->clk(clk);
        noc_sim_float->clk(clk);
        
        // Initialize and connect input fifos for int
        for (int i = 0; i < 64; i++) {
            char buf_name[32];
            sprintf(buf_name, "input_fifo_%d", i);
            input_buffers[i] = std::make_shared<sc_fifo<LLM_SIM_NOC::PacketPtr_t<int>>>(buf_name, 16);
            noc_sim->in_ports[i](*input_buffers[i]);
            
            sprintf(buf_name, "output_fifo_%d", i);
            output_fifos[i] = std::make_shared<fifo<LLM_SIM_NOC::PacketPtr_t<int>>>(buf_name, true, 16);
            noc_sim->out_fifos[i](*output_fifos[i]);
        }
        
        // Initialize and connect input fifos for float
        for (int i = 0; i < 64; i++) {
            char buf_name[32];
            sprintf(buf_name, "input_fifo_float_%d", i);
            input_buffers_float[i] = std::make_shared<sc_fifo<LLM_SIM_NOC::PacketPtr_t<float>>>(buf_name, 16);
            noc_sim_float->in_ports[i](*input_buffers_float[i]);
            
            sprintf(buf_name, "output_fifo_float_%d", i);
            output_fifos_float[i] = std::make_shared<fifo<LLM_SIM_NOC::PacketPtr_t<float>>>(buf_name, true, 16);
            noc_sim_float->out_fifos[i](*output_fifos_float[i]);
        }
        
        // Test stimulus process
        SC_THREAD(test_stimulus);
        
        // Result monitor processes
        SC_THREAD(result_monitor_int);
        SC_THREAD(result_monitor_float);
    }
    
    void test_stimulus() {
        // Wait for initialization
        wait(100, SC_NS);
        
        std::cout << "\n[TEST] Starting Comprehensive NoC Tests at " << sc_time_stamp() << std::endl;
        
        // Test Suite 1: Basic Functionality Tests
        if (run_basic_tests) {
            std::cout << "\n========== BASIC FUNCTIONALITY TESTS ==========" << std::endl;
            test_unicast_packet();
            wait(1000, SC_NS);
            
            test_multicast_packet();  
            wait(1000, SC_NS);
            
            test_multiple_packets();
            wait(1500, SC_NS);
            
            test_congestion();
            wait(2000, SC_NS);
        }
        
        // Test Suite 2: Payload Size Tests
        if (run_payload_tests) {
            std::cout << "\n========== PAYLOAD SIZE TESTS ==========" << std::endl;
            test_payload_sizes_comprehensive();
            wait(3000, SC_NS);
        }
        
        // Test Suite 3: Float Tests
        if (run_float_tests) {
            std::cout << "\n========== FLOAT PAYLOAD TESTS ==========" << std::endl;
            test_float_payloads();
            wait(2000, SC_NS);
        }
        
        // Test Suite 4: Extreme Stress Tests
        if (run_stress_tests) {
            std::cout << "\n========== STRESS TESTS ==========" << std::endl;
            test_maximum_distance();
            wait(2000, SC_NS);
            
            test_network_saturation();
            wait(3000, SC_NS);
            
            test_memory_stress();
            wait(2000, SC_NS);
        }
        
        std::cout << "\n[TEST] All test suites completed at " << sc_time_stamp() << std::endl;
        wait(2000, SC_NS);
        sc_stop();
    }
    
    // ========== Basic Tests ==========
    void test_unicast_packet() {
        std::cout << "\n=== Basic Test 1: Single Unicast Packet ===" << std::endl;
        
        auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<int>>();
        pkt->src_id = 0;
        pkt->dst_ids.push_back(63);
        pkt->flit_size = 8;
        pkt->cast_type = LLM_SIM_NOC::CastType::UNICAST;
        
        for (int i = 0; i < 32; i++) {
            pkt->payload.data.push_back(0xDEADBEEF + i);
        }
        
        if (input_buffers[0]->nb_write(pkt)) {
            std::cout << "[SUCCESS] Sent unicast packet from node 0 to node 63" << std::endl;
        } else {
            std::cout << "[ERROR] Failed to send unicast packet" << std::endl;
        }
    }
    
    void test_multicast_packet() {
        std::cout << "\n=== Basic Test 2: Multicast Packet ===" << std::endl;
        
        auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<int>>();
        pkt->src_id = 28;
        pkt->dst_ids.push_back(18);
        pkt->dst_ids.push_back(37);
        pkt->dst_ids.push_back(45);
        pkt->flit_size = 16;
        pkt->cast_type = LLM_SIM_NOC::CastType::MULTICAST;
        
        for (int i = 0; i < 64; i++) {
            pkt->payload.data.push_back(0xCAFEBABE + i);
        }
        
        if (input_buffers[28]->nb_write(pkt)) {
            std::cout << "[SUCCESS] Sent multicast packet from node 28 to nodes {18,37,45}" << std::endl;
        } else {
            std::cout << "[ERROR] Failed to send multicast packet" << std::endl;
        }
    }
    
    void test_multiple_packets() {
        std::cout << "\n=== Basic Test 3: Multiple Packets ===" << std::endl;
        
        for (int src = 0; src < 8; src++) {
            auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<int>>();
            pkt->src_id = src;
            pkt->dst_ids.push_back(63 - src);
            pkt->flit_size = 4;
            pkt->cast_type = LLM_SIM_NOC::CastType::UNICAST;
            
            for (int i = 0; i < 16; i++) {
                pkt->payload.data.push_back((src << 16) | i);
            }
            
            if (input_buffers[src]->nb_write(pkt)) {
                std::cout << "[SUCCESS] Sent packet " << src << " from node " << src << " to node " << (63-src) << std::endl;
            }
        }
    }
    
    void test_congestion() {
        std::cout << "\n=== Basic Test 4: Congestion Test ===" << std::endl;
        
        for (int src = 1; src < 16; src++) {
            auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<int>>();
            pkt->src_id = src;
            pkt->dst_ids.push_back(31);
            pkt->flit_size = 8;
            pkt->cast_type = LLM_SIM_NOC::CastType::UNICAST;
            
            for (int i = 0; i < 8; i++) {
                pkt->payload.data.push_back((src << 8) | i);
            }
            
            if (input_buffers[src]->nb_write(pkt)) {
                std::cout << "[SUCCESS] Congestion packet from node " << src << " to node 31" << std::endl;
            }
        }
    }
    
    // ========== Payload Size Tests ==========
    void test_payload_sizes_comprehensive() {
        std::cout << "\n=== Payload Test: Progressive Size Testing ===" << std::endl;
        
        std::vector<int> test_sizes = {10, 100, 1000, 10000, 50000};
        
        for (int size : test_sizes) {
            std::cout << "\n[PAYLOAD] Testing size: " << size << " elements (" 
                      << (size * sizeof(int)) << " bytes)" << std::endl;
            
            auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<int>>();
            pkt->src_id = 4;
            pkt->dst_ids.push_back(60);
            pkt->flit_size = std::max(4, size / 100);
            pkt->cast_type = LLM_SIM_NOC::CastType::UNICAST;
            
            pkt->payload.data.clear();
            pkt->payload.data.reserve(size);
            
            for (int i = 0; i < size; i++) {
                uint32_t pattern = (0x12345678) | (i << 8) | (size & 0xFF);
                pkt->payload.data.push_back(pattern);
            }
            
            bool injected = false;
            int retry_count = 0;
            const int max_retries = 50;
            
            while (retry_count < max_retries && !injected) {
                if (input_buffers[4]->nb_write(pkt)) {
                    injected = true;
                    std::cout << "[SUCCESS] Injected " << size << " element packet at time " 
                              << sc_time_stamp() << std::endl;
                } else {
                    retry_count++;
                    wait(200, SC_NS);
                    if (retry_count % 10 == 0) {
                        std::cout << "[RETRY] Attempt " << retry_count << "/" << max_retries 
                                  << " for size " << size << std::endl;
                    }
                }
            }
            
            if (!injected) {
                std::cout << "[WARNING] Failed to inject " << size << " element packet after " 
                          << max_retries << " retries" << std::endl;
            }
            
            // Wait for processing - calculate estimated processing time
            int estimated_time_ns = pkt->flit_size * 3 * 14 * 10;
            wait(std::max(1000, estimated_time_ns), SC_NS);
        }
    }
    
    // ========== Float Tests ==========
    void test_float_payloads() {
        std::cout << "\n=== Float Test: Float Payload Testing ===" << std::endl;
        
        std::vector<int> sizes = {16, 256, 1024};
        
        for (int size : sizes) {
            std::cout << "\n[FLOAT] Testing " << size << " float elements" << std::endl;
            
            auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<float>>();
            pkt->src_id = 8;
            pkt->dst_ids.push_back(56);
            pkt->flit_size = std::max(4, size / 50);
            pkt->cast_type = LLM_SIM_NOC::CastType::UNICAST;
            
            for (int i = 0; i < size; i++) {
                float value = 3.14159f * i + 2.71828f;
                pkt->payload.data.push_back(value);
            }
            
            if (input_buffers_float[8]->nb_write(pkt)) {
                std::cout << "[SUCCESS] Sent float packet with " << size << " elements" << std::endl;
            } else {
                std::cout << "[WARNING] Failed to send float packet" << std::endl;
            }
            
            wait(1000, SC_NS);
        }
    }
    
    // ========== Stress Tests ==========
    void test_maximum_distance() {
        std::cout << "\n=== Stress Test 1: Maximum Distance ===" << std::endl;
        
        struct CornerPair {
            int src, dst;
            const char* name;
        } corner_pairs[] = {
            {0, 63, "Top-Left to Bottom-Right"},
            {7, 56, "Top-Right to Bottom-Left"},  
            {56, 7, "Bottom-Left to Top-Right"},
            {63, 0, "Bottom-Right to Top-Left"}
        };
        
        for (const auto& pair : corner_pairs) {
            auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<int>>();
            pkt->src_id = pair.src;
            pkt->dst_ids.push_back(pair.dst);
            pkt->flit_size = 32;
            pkt->cast_type = LLM_SIM_NOC::CastType::UNICAST;
            
            for (int i = 0; i < 128; i++) {
                pkt->payload.data.push_back(0x12345678 + (pair.src << 16) + i);
            }
            
            if (input_buffers[pair.src]->nb_write(pkt)) {
                std::cout << "[SUCCESS] Maximum distance: " << pair.name 
                          << " (distance=14 hops)" << std::endl;
            }
        }
    }
    
    void test_network_saturation() {
        std::cout << "\n=== Stress Test 2: Network Saturation ===" << std::endl;
        
        for (int src = 0; src < 32; src++) {
            int dst = 63 - src;
            
            auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<int>>();
            pkt->src_id = src;
            pkt->dst_ids.push_back(dst);
            pkt->flit_size = 16;
            pkt->cast_type = LLM_SIM_NOC::CastType::UNICAST;
            
            for (int i = 0; i < 64; i++) {
                pkt->payload.data.push_back((src << 24) | (dst << 16) | i);
            }
            
            if (input_buffers[src]->nb_write(pkt)) {
                if (src % 8 == 0) {
                    std::cout << "[SUCCESS] Saturation packet " << src << " -> " << dst << std::endl;
                }
            }
        }
    }
    
    void test_memory_stress() {
        std::cout << "\n=== Stress Test 3: Memory Stress ===" << std::endl;
        
        const int medium_size = 16384; // 64KB per packet
        const int num_packets = 4;
        
        try {
            for (int i = 0; i < num_packets; i++) {
                auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<int>>();
                pkt->src_id = i * 4;
                pkt->dst_ids.push_back(60 - (i * 4));
                pkt->flit_size = 64;
                pkt->cast_type = LLM_SIM_NOC::CastType::UNICAST;
                
                pkt->payload.data.reserve(medium_size);
                for (int j = 0; j < medium_size; j++) {
                    uint32_t stress_pattern = (0xDEADBEEF) | (i << 28) | (j & 0xFFFFFFF);
                    pkt->payload.data.push_back(stress_pattern);
                }
                
                if (input_buffers[pkt->src_id]->nb_write(pkt)) {
                    std::cout << "[SUCCESS] Memory stress packet " << (i+1) << "/" << num_packets 
                              << " (64KB each)" << std::endl;
                } else {
                    std::cout << "[WARNING] Failed to inject memory stress packet " << (i+1) << std::endl;
                }
                wait(10, SC_NS);
            }
            
        } catch (const std::exception& e) {
            std::cout << "[ERROR] Memory stress test exception: " << e.what() << std::endl;
        }
    }
    
    // ========== Result Monitors ==========
    void result_monitor_int() {
        int packets_received = 0;
        
        while (true) {
            wait(50, SC_NS);
            
            for (int i = 0; i < 64; i++) {
                LLM_SIM_NOC::PacketPtr_t<int> received_pkt;
                if (output_fifos[i]->nb_read(received_pkt)) {
                    packets_received++;
                    int payload_size = received_pkt->payload.data.size();
                    
                    std::cout << "[RESULT-INT] Packet (" << payload_size << " elements) received at node " << i 
                              << " from source " << received_pkt->src_id
                              << " at time " << sc_time_stamp() 
                              << " (Total: " << packets_received << ")" << std::endl;
                    
                    // Verify payload integrity for sample points
                    if (!received_pkt->payload.data.empty()) {
                        uint32_t first = received_pkt->payload.data[0];
                        uint32_t last = received_pkt->payload.data[payload_size - 1];
                        
                        std::cout << "         [VERIFY] First: 0x" << std::hex << first 
                                  << ", Last: 0x" << last << std::dec << std::endl;
                    }
                }
            }
        }
    }
    
    void result_monitor_float() {
        int float_packets_received = 0;
        
        while (true) {
            wait(50, SC_NS);
            
            for (int i = 0; i < 64; i++) {
                LLM_SIM_NOC::PacketPtr_t<float> received_pkt;
                if (output_fifos_float[i]->nb_read(received_pkt)) {
                    float_packets_received++;
                    int payload_size = received_pkt->payload.data.size();
                    
                    std::cout << "[RESULT-FLOAT] Float packet (" << payload_size << " elements) received at node " << i 
                              << " from source " << received_pkt->src_id
                              << " at time " << sc_time_stamp() 
                              << " (Total: " << float_packets_received << ")" << std::endl;
                    
                    if (!received_pkt->payload.data.empty()) {
                        float first = received_pkt->payload.data[0];
                        float last = received_pkt->payload.data[payload_size - 1];
                        
                        std::cout << "         [VERIFY] First: " << std::fixed << std::setprecision(6) << first 
                                  << ", Last: " << last << std::endl;
                    }
                }
            }
        }
    }
};

int sc_main(int argc, char* argv[]) {
    std::cout << "===============================================" << std::endl;
    std::cout << "         Comprehensive NoC Test Suite        " << std::endl;
    std::cout << "===============================================" << std::endl;
    std::cout << "Network Size: 8x8" << std::endl;
    std::cout << "Total Nodes: 64" << std::endl;
    std::cout << "Buffer Depth: 4" << std::endl;
    std::cout << "NoC Lanes: 8" << std::endl;
    std::cout << "===============================================" << std::endl;

    NoCSim_Testbench testbench("testbench");
    
    // You can modify these flags to enable/disable specific test suites
    if (argc > 1) {
        std::string test_type(argv[1]);
        testbench.run_basic_tests = (test_type == "all" || test_type == "basic");
        testbench.run_payload_tests = (test_type == "all" || test_type == "payload");
        testbench.run_float_tests = (test_type == "all" || test_type == "float");
        testbench.run_stress_tests = (test_type == "all" || test_type == "stress");
        
        std::cout << "Running test suite: " << test_type << std::endl;
    } else {
        std::cout << "Running all test suites (use 'basic', 'payload', 'float', 'stress', or 'all' as arguments)" << std::endl;
    }
    
    sc_start();
    
    std::cout << "\n===============================================" << std::endl;
    std::cout << "         Simulation Completed Successfully    " << std::endl;
    std::cout << "         Final time: " << sc_time_stamp() << std::endl;
    std::cout << "===============================================" << std::endl;
    
    return 0;
}
