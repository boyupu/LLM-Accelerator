#include <systemc.h>
#include <vector>
#include <iostream>
#include <memory>
#include <cmath>
#include "Core/VectorUnit/VectorUnit.h"
#include "Core/VectorUnit/VectorOp.h"
#include "utils/buffer.h"
#include "Core/VectorUnit/vector_params.h"
#include "utils/BaseInst.h"

// Due to the template nature of VectorUnit, we need to include the .cpp file 
// to ensure the compiler can find the implementation for the template.
#include "Core/VectorUnit/VectorUnit.cpp"
#include "Core/VectorUnit/VectorOp.cpp"

using namespace LLM_SIM_VEC;
using namespace LLM_SIM_INST;

// Simulation parameters
const double CLOCK_PERIOD = 1.0; // Clock period in ns

// Testbench for VectorUnit
SC_MODULE(Testbench) {
    sc_clock clk;
    VectorUnit<float> vector_unit;

    // Buffers to connect to VectorUnit
    buffer<std::shared_ptr<std::vector<float>>> input_buffer;
    buffer<std::shared_ptr<std::vector<float>>> weight_buffer;
    buffer<std::shared_ptr<std::vector<float>>> output_buffer;
    buffer<VectorInstPtr_t> inst_buffer;
    sc_signal<bool> vector_busy;

    void source() {
        // Initialize buffers
        auto input_vec = std::make_shared<std::vector<float>>(VEC_SIZE, 0.0f);
        auto weight_vec = std::make_shared<std::vector<float>>(VEC_SIZE, 0.0f);
        input_buffer.nb_write(input_vec);
        weight_buffer.nb_write(weight_vec);
        wait(1, SC_NS);

        // Test 1: Vector Add
        std::cout << "--- Test 1: Vector ADD ---" << std::endl;
        auto input_vec1 = std::make_shared<std::vector<float>>(VEC_SIZE);
        auto weight_vec1 = std::make_shared<std::vector<float>>(VEC_SIZE);
        for (int i = 0; i < VEC_SIZE; ++i) {
            (*input_vec1)[i] = i;
            (*weight_vec1)[i] = VEC_SIZE - i;
        }
        auto inst1 = std::make_shared<VectorInst_t>();
        inst1->mode = VectorInst_t::VectorMode_t::ADD;
        inst1->dim = VEC_SIZE;

        input_buffer.nb_write(input_vec1);
        weight_buffer.nb_write(weight_vec1);
        inst_buffer.nb_write(inst1);
        
        wait(10, SC_NS); // Let signals propagate

        // wait(10, SC_NS); // Wait for operation to complete
        int wait_cycles = 0;
        std::cout << "[Testbench] Waiting for output..." << std::endl;
        while(output_buffer.empty()) {
            if(wait_cycles > 1000) {
                std::cout << "Timeout waiting for output buffer to be filled." << std::endl;
                sc_stop();
                return;
            }
            wait_cycles++;
            wait(CLOCK_PERIOD, SC_NS);
        }
        std::cout << "[Testbench] Output received at cycle " << wait_cycles << std::endl;
        
        if (!output_buffer.empty()) {
            std::shared_ptr<std::vector<float>> result;
            if(output_buffer.nb_read(result)) {
                std::cout << "ADD Result: ";
                if (result) {
                    // Print first few for brevity, creating lots of output might hide issues
                    for(int k=0; k<std::min(10, (int)result->size()); ++k) std::cout << (*result)[k] << " ";
                    if (result->size() > 10) std::cout << "...";
                    std::cout << std::endl;
                    
                    // Verification
                    bool pass = true;
                    for(int i=0; i<VEC_SIZE; ++i) {
                        if (std::abs((*result)[i] - VEC_SIZE) > 1e-6) { 
                            pass = false;
                            // std::cout << "Number " << i << " failed !!!" << std::endl;
                        }
                    }
                    std::cout << "Verification: " << (pass ? "PASS" : "FAIL") << std::endl;
                } else {
                    std::cout << "Result pointer is null!" << std::endl;
                }
            } else {
                std::cout << "nb_read failed despite !empty() check!" << std::endl;
            }
        }
        std::cout << std::endl;

        // Test 2: Vector MUL
        std::cout << "--- Test 2: Vector MUL ---" << std::endl;
        auto input_vec2 = std::make_shared<std::vector<float>>(VEC_SIZE);
        auto weight_vec2 = std::make_shared<std::vector<float>>(VEC_SIZE);
        for (int i = 0; i < VEC_SIZE; ++i) {
            (*input_vec2)[i] = i + 1;
            (*weight_vec2)[i] = 2.0;
        }
        auto inst2 = std::make_shared<VectorInst_t>();
        inst2->mode = VectorInst_t::VectorMode_t::MUL;
        inst2->dim = VEC_SIZE;

        input_buffer.nb_write(input_vec2);
        weight_buffer.nb_write(weight_vec2);
        inst_buffer.nb_write(inst2);

        wait(10, SC_NS);
        wait_cycles = 0;
        std::cout << "[Testbench] Waiting for output (MUL)..." << std::endl;
        while(output_buffer.empty()) {
            if(wait_cycles > 1000) {
                std::cout << "Timeout waiting for output buffer to be filled." << std::endl;
                sc_stop();
                return;
            }
            wait_cycles++;
            wait(CLOCK_PERIOD, SC_NS);
        }

        if (!output_buffer.empty()) {
            std::shared_ptr<std::vector<float>> result;
            if(output_buffer.nb_read(result)) {
                std::cout << "MUL Result: ";
                if(result) {
                    for(int k=0; k<std::min(10, (int)result->size()); ++k) std::cout << (*result)[k] << " ";
                    std::cout << std::endl;

                    // Verification
                    bool pass = true;
                    for(int i=0; i<VEC_SIZE; ++i) {
                        if (std::abs((*result)[i] - (i + 1) * 2.0) > 1e-6) {
                            pass = false;
                        }
                    }
                    std::cout << "Verification: " << (pass ? "PASS" : "FAIL") << std::endl;
                }
            }
        }
        std::cout << std::endl;

        // Test 3: Vector DOT (Note: DOT is not a standard mode in the provided VectorOp.cpp, assuming it should be another operation or custom test)
        // Let's test another ADD to show the flow
        std::cout << "--- Test 3: Another Vector ADD ---" << std::endl;
        auto input_vec3 = std::make_shared<std::vector<float>>(VEC_SIZE);
        auto weight_vec3 = std::make_shared<std::vector<float>>(VEC_SIZE);
        for (int i = 0; i < VEC_SIZE; ++i) {
            (*input_vec3)[i] = 10;
            (*weight_vec3)[i] = 20;
        }
        auto inst3 = std::make_shared<VectorInst_t>();
        inst3->mode = VectorInst_t::VectorMode_t::ADD;
        inst3->dim = VEC_SIZE;

        input_buffer.nb_write(input_vec3);
        weight_buffer.nb_write(weight_vec3);
        inst_buffer.nb_write(inst3);

        wait(10, SC_NS);
        wait_cycles = 0;
        std::cout << "[Testbench] Waiting for output (2nd ADD)..." << std::endl;
        while(output_buffer.empty()) {
            if(wait_cycles > 1000) {
                std::cout << "Timeout waiting for output buffer to be filled." << std::endl;
                sc_stop();
                return;
            }
            wait_cycles++;
            wait(CLOCK_PERIOD, SC_NS);
        }

        if (!output_buffer.empty()) {
            std::shared_ptr<std::vector<float>> result;
            if (output_buffer.nb_read(result)) {
                std::cout << "ADD Result 2: ";
                if(result) {
                    for(int k=0; k<std::min(10, (int)result->size()); ++k) std::cout << (*result)[k] << " ";
                    std::cout << std::endl;
                    // Verification
                    bool pass = true;
                    for(int i=0; i<VEC_SIZE; ++i) {
                        if (std::abs((*result)[i] - 30) > 1e-6) pass = false;
                    }
                    std::cout << "Verification: " << (pass ? "PASS" : "FAIL") << std::endl;
                }
            }
        }
        std::cout << std::endl;

        // Test 4: RMS Normalization
        std::cout << "--- Test 4: RMS Normalization ---" << std::endl;
        using std::sqrt;
        auto input_vec4 = std::make_shared<std::vector<float>>(VEC_SIZE);
        auto weight_vec4 = std::make_shared<std::vector<float>>(VEC_SIZE);
        float sum_sq = 0.0f;
        for (int i = 0; i < VEC_SIZE; ++i) {
            (*input_vec4)[i] = static_cast<float>(i % 10 + 1); // Avoid large numbers
            (*weight_vec4)[i] = 1.0f; // Scale by 1
            sum_sq += (*input_vec4)[i] * (*input_vec4)[i];
        }
        float rms_expected = sqrt(sum_sq / VEC_SIZE);
        float rms_eps = 1e-5;

        auto inst4 = std::make_shared<VectorInst_t>();
        inst4->mode = VectorInst_t::VectorMode_t::RMS;
        inst4->dim = VEC_SIZE;

        input_buffer.nb_write(input_vec4);
        weight_buffer.nb_write(weight_vec4);
        inst_buffer.nb_write(inst4);

        wait(10, SC_NS);
        wait_cycles = 0;
        std::cout << "[Testbench] Waiting for output (RMS)..." << std::endl;
        while(output_buffer.empty()) {
            if(wait_cycles > 1000) {
                std::cout << "Timeout waiting for output buffer to be filled." << std::endl;
                break;
            }
            wait_cycles++;
            wait(CLOCK_PERIOD, SC_NS);
        }

        if (!output_buffer.empty()) {
            std::shared_ptr<std::vector<float>> result;
            if(output_buffer.nb_read(result)) {
                std::cout << "RMS Result: ";
                if(result) {
                    for(int k=0; k<std::min(10, (int)result->size()); ++k) std::cout << (*result)[k] << " ";
                    std::cout << std::endl;
                    bool pass = true;
                    for(int i=0; i<VEC_SIZE; ++i) {
                        float expected = ((*input_vec4)[i] * (*weight_vec4)[i]) / (rms_expected + rms_eps);
                        if (std::abs((*result)[i] - expected) > 1e-4) {
                            // std::cout << "Idx " << i << " Exp: " << expected << " Got: " << (*result)[i] << std::endl;
                            pass = false;
                        }
                    }
                    std::cout << "Verification: " << (pass ? "PASS" : "FAIL") << std::endl;
                }
            }
        }
        std::cout << std::endl;

        // Test 5: ROPE
        std::cout << "--- Test 5: ROPE ---" << std::endl;
        auto input_vec5 = std::make_shared<std::vector<float>>(VEC_SIZE);
        auto weight_vec5 = std::make_shared<std::vector<float>>(VEC_SIZE);
        // Set up pairs. i (even) and i+1 (odd)
        for (int k = 0; k < VEC_SIZE / 2; ++k) {
            int i0 = 2 * k;
            int i1 = i0 + 1;
            (*input_vec5)[i0] = 1.0f; 
            (*input_vec5)[i1] = 0.0f;
            // Rotate by 90 degrees: cos=0, sin=1
            (*weight_vec5)[i0] = 0.0f; // cos
            (*weight_vec5)[i1] = 1.0f; // sin
        }
        
        auto inst5 = std::make_shared<VectorInst_t>();
        inst5->mode = VectorInst_t::VectorMode_t::ROPE;
        inst5->dim = VEC_SIZE;

        input_buffer.nb_write(input_vec5);
        weight_buffer.nb_write(weight_vec5);
        inst_buffer.nb_write(inst5);

        wait(10, SC_NS);
        wait_cycles = 0;
        std::cout << "[Testbench] Waiting for output (ROPE)..." << std::endl;
        while(output_buffer.empty()) {
            if(wait_cycles > 1000) {
                std::cout << "Timeout waiting for output buffer to be filled." << std::endl;
                break;
            }
            wait_cycles++;
            wait(CLOCK_PERIOD, SC_NS);
        }

        if (!output_buffer.empty()) {
            std::shared_ptr<std::vector<float>> result;
            if(output_buffer.nb_read(result)) {
                std::cout << "ROPE Result: ";
                if(result) {
                    for(int k=0; k<std::min(10, (int)result->size()); ++k) std::cout << (*result)[k] << " ";
                    std::cout << std::endl;
                    bool pass = true;
                    // VectorOp implementation:
                    // y0 = a*cos - b*sin = 1*0 - 0*1 = 0
                    // y1 = a*sin + b*cos = 1*1 + 0*0 = 1 (wait, my calculation above: 1*1 + 0*0 = 1? No, a=1, sin=1. 1*1 = 1)
                    // Correct: y1 = 1*1 + 0*0 = 1.
                    for(int k = 0; k < VEC_SIZE / 2; ++k) {
                        int i0 = 2 * k;
                        int i1 = i0 + 1;
                        if (std::abs((*result)[i0] - 0.0f) > 1e-5 || std::abs((*result)[i1] - 1.0f) > 1e-5) {
                            pass = false;
                        }
                    }
                    std::cout << "Verification: " << (pass ? "PASS" : "FAIL") << std::endl;
                }
            }
        }
        std::cout << std::endl;

        // Test 6: Softmax
        std::cout << "--- Test 6: Softmax ---" << std::endl;
        using std::exp;
        auto input_vec6 = std::make_shared<std::vector<float>>(VEC_SIZE);
        // Use small input values to avoid overflow/underflow issues in simple check
        // e.g. all 0s -> should be 1/VEC_SIZE
        for(int i = 0; i < VEC_SIZE; ++i) (*input_vec6)[i] = 0.0f;

        auto inst6 = std::make_shared<VectorInst_t>();
        inst6->mode = VectorInst_t::VectorMode_t::SOFTMAX;
        inst6->dim = VEC_SIZE;

        input_buffer.nb_write(input_vec6);
        // Softmax doesn't use weight buffer, but VectorUnit might check it? 
        // Logic in VectorUnit reads weight buffer if not empty. Let's provide dummy weight.
        weight_buffer.nb_write(std::make_shared<std::vector<float>>(VEC_SIZE, 0.0f)); 
        inst_buffer.nb_write(inst6);

        wait(10, SC_NS);
        wait_cycles = 0;
        std::cout << "[Testbench] Waiting for output (Softmax)..." << std::endl;
        while(output_buffer.empty()) {
            if(wait_cycles > 2000) {  // softmax need a lot of time for executing
                std::cout << "Timeout waiting for output buffer to be filled." << std::endl;
                break;
            }
            wait_cycles++;
            wait(CLOCK_PERIOD, SC_NS);
        }

        if (!output_buffer.empty()) {
            std::shared_ptr<std::vector<float>> result;
            if(output_buffer.nb_read(result)) {
                std::cout << "Softmax Result: ";
                if(result) {
                    for(int k=0; k<std::min(10, (int)result->size()); ++k) std::cout << (*result)[k] << " ";
                    std::cout << std::endl;
                    bool pass = true;
                    float expected = 1.0f / VEC_SIZE;
                    float sum = 0.0f;
                    for(int i = 0; i < VEC_SIZE; ++i) {
                        sum += (*result)[i];
                        if (std::abs((*result)[i] - expected) > 1e-6) pass = false;
                    }
                    // Also check sum to be approx 1.0
                    if (std::abs(sum - 1.0f) > 1e-4) {
                        std::cout << "Softmax sum: " << sum << " (expected 1.0)" << std::endl;
                        pass = false;
                    }
                    std::cout << "Verification: " << (pass ? "PASS" : "FAIL") << std::endl;
                }
            }
        }
        std::cout << std::endl;

        // Test 7: SiLU
        std::cout << "--- Test 7: SiLU ---" << std::endl;
        auto input_vec7 = std::make_shared<std::vector<float>>(VEC_SIZE);
        for(int i = 0; i < VEC_SIZE; ++i) {
            // Test positive, zero, negative
            if (i % 3 == 0) (*input_vec7)[i] = 10.0f; 
            else if (i % 3 == 1) (*input_vec7)[i] = 0.0f;
            else (*input_vec7)[i] = -10.0f;
        }

        auto inst7 = std::make_shared<VectorInst_t>();
        inst7->mode = VectorInst_t::VectorMode_t::SILU;
        inst7->dim = VEC_SIZE;

        input_buffer.nb_write(input_vec7);
        weight_buffer.nb_write(std::make_shared<std::vector<float>>(VEC_SIZE, 0.0f)); // Dummy
        inst_buffer.nb_write(inst7);

        wait(10, SC_NS);
        wait_cycles = 0;
        std::cout << "[Testbench] Waiting for output (SiLU)..." << std::endl;
        while(output_buffer.empty()) {
            if(wait_cycles > 1000) {
                std::cout << "Timeout waiting for output buffer to be filled." << std::endl;
                break;
            }
            wait_cycles++;
            wait(CLOCK_PERIOD, SC_NS);
        }

        if (!output_buffer.empty()) {
            std::shared_ptr<std::vector<float>> result;
            if(output_buffer.nb_read(result)) {
                std::cout << "SiLU Result: ";
                if(result) {
                    for(int k=0; k<std::min(10, (int)result->size()); ++k) std::cout << (*result)[k] << " ";
                    std::cout << std::endl;
                    bool pass = true;
                    // Sigmoid(10) ~ 1. SiLU(10) ~ 10.
                    // Sigmoid(0) = 0.5. SiLU(0) = 0.
                    // Sigmoid(-10) ~ 0. SiLU(-10) ~ 0.
                    for(int i = 0; i < VEC_SIZE; ++i) {
                        float val = (*input_vec7)[i];
                        float sigmoid = 1.0f / (1.0f + std::exp(-val));
                        float expected = val * sigmoid;
                        if (std::abs((*result)[i] - expected) > 1e-4) {
                            pass = false;
                        }
                    }
                    std::cout << "Verification: " << (pass ? "PASS" : "FAIL") << std::endl;
                }
            }
        }

        sc_stop();
    }

    SC_CTOR(Testbench) 
        : clk("clk", CLOCK_PERIOD, SC_NS), 
          vector_unit("vector_unit"),
          input_buffer("input_buffer"),
          weight_buffer("weight_buffer"),
          output_buffer("output_buffer"),
          inst_buffer("inst_buffer")
    {
        // Connect VectorUnit to buffers
        vector_unit.clk(clk);
        vector_unit.input_buffer_in(input_buffer);
        vector_unit.weight_buffer_in(weight_buffer);
        vector_unit.output_buffer_out(output_buffer);
        vector_unit.vector_inst_in(inst_buffer);
        vector_unit.vector_busy(vector_busy);

        SC_THREAD(source);
        sensitive << clk;
    }
};

int sc_main(int argc, char* argv[]) {
    Testbench tb("tb");
    sc_start();
    return 0;
}
