#include "Core/MainCtrl/Decoder/Decoder.h"


Decoder::Decoder(bool test_flag) : test_flag_(test_flag) {
    array_dec_ = new ArrayDec(test_flag_);
    vector_dec_ = new VectorDec(test_flag_);
    dma_dec_ = new DMADec(test_flag_);
    noc_dec_ = new NoCDec(test_flag_);
    dram_dec_ = new DRAMDec(test_flag_);
}

BaseInstPtr_t Decoder::decode() { // function for test mode
    const int rand_num = rand() % 5; // generate a random number between 0 and 4
    switch(rand_num) {
        case 0: {
            return array_dec_->decode();
        }
        case 1: {
            return vector_dec_->decode();
        }
        case 2: {
            return dma_dec_->decode();
        }
        case 3: {
            return noc_dec_->decode();
        }
        case 4: {
            return dram_dec_->decode();
        }
        default: {
            return nullptr;
        }
    }
}

BaseInstPtr_t Decoder::decode(const std::string& inst_str) { // function for normal mode
    // split the string by " " and get the first part as the opcode
    std::istringstream iss(inst_str);
    std::string opcode;
    iss >> opcode;
    if(opcode == "ARRAY") {
        return array_dec_->decode(inst_str);
    } else if(opcode == "VECTOR") {
        return vector_dec_->decode(inst_str);
    } else if(opcode == "DMA") {
        return dma_dec_->decode(inst_str);
    } else if(opcode == "NOC") {
        return noc_dec_->decode(inst_str);
    } else if(opcode == "DRAM") {
        return dram_dec_->decode(inst_str);
    } else {
        std::cerr << "Unknown opcode: " << opcode << std::endl;
        return nullptr;
    }
}