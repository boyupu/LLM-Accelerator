#ifndef LLM_SIM_DECODER_H
#define LLM_SIM_DECODER_H

#include <iostream>
#include <vector>
#include <map>
#include <string>
#include <random>
#include <sstream>
#include <memory>

#include "utils/BaseInst.h"
#include "Core/MainCtrl/Decoder/ArrayDec/ArrayDec.h"
#include "Core/MainCtrl/Decoder/VectorDec/VectorDec.h"
#include "Core/MainCtrl/Decoder/DMADec/DMADec.h"
#include "Core/MainCtrl/Decoder/NoCDec/NoCDec.h"
#include "Core/MainCtrl/Decoder/DRAMDec/DRAMDec.h"


class Decoder {
    public:
        Decoder(bool test_flag=false);
        BaseInstPtr_t decode();
        BaseInstPtr_t decode(const std::string& inst_str);
    private:
        ArrayDec* array_dec_;
        VectorDec* vector_dec_;
        DMADec* dma_dec_;
        NoCDec* noc_dec_;
        DRAMDec* dram_dec_;
        const bool test_flag_;
};

#endif