#ifndef LLM_SIM_BASEINST_H
#define LLM_SIM_BASEINST_H

#include <iostream>
#include <memory>
#include <string>
#include <systemc.h>

#include "utils/bufferAddr.h"
#include "utils/Req.h"
#include "NoC_sim/noc_utils.h"

namespace LLM_SIM_INST {
enum InstType_t{
    NONE,
    TCORE,
    ARRAY,
    VECTOR,
    DMA,
    NOC,
    DRAM,
    NUM_TYPES
};

class BaseInst_t {
    public:
        BaseInst_t() : type_(InstType_t::NONE) {}  // Default to NONE
        virtual ~BaseInst_t() = default;  // Virtual destructor for proper cleanup
        InstType_t getType() const { return type_; }
        InstType_t type_;    
};
using BaseInstPtr_t = std::shared_ptr<BaseInst_t>;

class TCoreInst_t: public BaseInst_t {
    public:
        explicit TCoreInst_t() { this->type_ = InstType_t::TCORE; }  // Default to TCORE
        enum TCoreMode_t {
            WAIT,
            NUM_MODES
        };
        TCoreMode_t mode;
};
using TCoreInstPtr_t = std::shared_ptr<TCoreInst_t>;


// Inherited classes for different instruction types
class ArrayInst_t : public BaseInst_t {
    public:
    // Enum declared first so it can be used in constructor parameters below
        enum ArrayMode_t {
            IS = 0,
            OS = 1,
            QK = 2,
            SV = 3,
            NUM_MODES = 4
        };
        explicit ArrayInst_t(ArrayMode_t mode, int row, int col, LLM_SIM_DRAM::ReqPtr_t req_ptr) : req_ptr(req_ptr), row(row), col(col), mode(mode) {
            this->type_ = InstType_t::ARRAY;
        }
        
        const LLM_SIM_DRAM::ReqPtr_t req_ptr; // optional, only used for ARRAY instructions that directly access DRAM
        const int row;
        const int col;
        const ArrayMode_t mode;

        
};
using ArrayInstPtr_t = std::shared_ptr<ArrayInst_t>;


// VectorInst
class VectorInst_t: public BaseInst_t {
    public:
        // Enum declared first so it can be used in constructor parameters below
        enum VectorMode_t {
            IDLE = 0,
            RMS = 1,
            ROPE = 2,
            SOFTMAX = 3,
            SILU = 4,
            ADD = 5,
            MUL = 6,
            NUM_OPS = 7
        };
        explicit VectorInst_t(VectorMode_t mode, int dim) : dim(dim), mode(mode) {
            this->type_ = InstType_t::VECTOR;
        }
        const int dim;
        const VectorMode_t mode;

        // explicit VectorInst_t() { this->type_ = InstType_t::VECTOR; }
        
};
using VectorInstPtr_t = std::shared_ptr<VectorInst_t>;

// NoC Inst for Router
class NoCInst_t: public BaseInst_t {
    public:
        explicit NoCInst_t(int src_id, int dst_id, LLM_SIM_BUF::BaseAddrPtr_t src_buf, LLM_SIM_BUF::BaseAddrPtr_t dst_buf, int index, int length) : 
        src_id(src_id), dst_id(dst_id), src_buf(src_buf), dst_buf(dst_buf), index(index), length(length) { this->type_ = InstType_t::NOC; }
        // NOC-specific members and methods
        const int src_id;
        const int dst_id;
        const LLM_SIM_BUF::BaseAddrPtr_t src_buf;
        const LLM_SIM_BUF::BaseAddrPtr_t dst_buf;
        const int index; 
        const int length;
        LLM_SIM_NOC::CastType cast_type; // unicast or multicast
};
using NoCInstPtr_t = std::shared_ptr<NoCInst_t>;

// DMAInst 
// Warning: Integrate DRAM and NoC instruction in this version
class DMAInst_t: public BaseInst_t {
    public:
        // For DMA Normal instructions that do not directly correspond to DRAM accesses and we do not need to track them with a Req_t, we can use this constructor
        explicit DMAInst_t(LLM_SIM_BUF::BaseAddrPtr_t src, LLM_SIM_BUF::BaseAddrPtr_t dst, size_t length, size_t index, bool is_noc=false, bool is_dram=false) : 
        src_ptr(src), dst_ptr(dst), index(index), length(length), is_noc(is_noc), is_dram(is_dram), req_ptr(nullptr), noc_inst_ptr(nullptr) {
            this->type_ = InstType_t::DMA;
        }
        // For DMA NoC RECV: src_ptr=nullptr (data arrives via noc_recv_in fifo)
        explicit DMAInst_t(LLM_SIM_INST::NoCInstPtr_t noc_inst_ptr, LLM_SIM_BUF::BaseAddrPtr_t dst, size_t length, size_t index, bool is_noc=true, bool is_dram=false) : 
        src_ptr(nullptr), dst_ptr(dst), index(index), length(length), is_noc(is_noc), is_dram(is_dram), req_ptr(nullptr), noc_inst_ptr(noc_inst_ptr) {
            this->type_ = InstType_t::DMA;
        }
        // For DMA NoC SEND: src_ptr set (data read from local buf), noc_inst_ptr carries routing
        explicit DMAInst_t(LLM_SIM_BUF::BaseAddrPtr_t src, LLM_SIM_INST::NoCInstPtr_t noc_inst_arg, size_t length, size_t index) :
        src_ptr(src), dst_ptr(nullptr), index(index), length(length), is_noc(true), is_dram(false), req_ptr(nullptr), noc_inst_ptr(noc_inst_arg) {
            this->type_ = InstType_t::DMA;
        }
        // For DMA instructions that directly correspond to DRAM accesses and we want to track them with a Req_t, we can use this constructor
        explicit DMAInst_t(LLM_SIM_DRAM::ReqPtr_t req_ptr, LLM_SIM_BUF::BaseAddrPtr_t dst, size_t index, bool is_noc=false, bool is_dram=true) :
        src_ptr(nullptr), dst_ptr(dst), index(index), length(req_ptr ? req_ptr->len : 0), is_noc(is_noc), is_dram(is_dram), req_ptr(req_ptr), noc_inst_ptr(nullptr) {
            this->type_ = InstType_t::DMA;
        }
        // DMA-specific members and methods
        // e.g., source/destination addresses, transfer size, etc.
        const LLM_SIM_BUF::BaseAddrPtr_t src_ptr;
        const LLM_SIM_BUF::BaseAddrPtr_t dst_ptr;
        const size_t index;
        const size_t length;
        const bool is_noc;
        const bool is_dram;
        const LLM_SIM_DRAM::ReqPtr_t req_ptr; // optional, only used if this DMAInst directly corresponds to a DRAM access and we want to track it with a Req_t
        const LLM_SIM_INST::NoCInstPtr_t noc_inst_ptr; // optional, only used if this DMAInst directly corresponds to a NoC access and we want to track it with a NoCInst_t
};
using DMAInstPtr_t = std::shared_ptr<DMAInst_t>;



/*  
    These instruction types are not used right now
    They may be used in the next version of hardware
*/

class DRAMInst_t: public BaseInst_t {
    public:
        explicit DRAMInst_t(std::string access_name, size_t length, bool is_read) : access_name(access_name), length(length), is_read(is_read) { this->type_ = InstType_t::DRAM; }
        // DRAM-specific members and methods
        const std::string access_name;
        const size_t length;
        const bool is_read; // true for read, false for write
};
using DRAMInstPtr_t = std::shared_ptr<DRAMInst_t>;

}

#endif