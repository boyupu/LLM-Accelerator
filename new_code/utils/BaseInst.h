#ifndef LLM_SIM_BASEINST_H
#define LLM_SIM_BASEINST_H

#include <iostream>
#include <memory>
#include <string>
#include <systemc.h>

#include "utils/bufferAddr.h"
// Forward-declare Req_t to break the circular include (Req.h -> BaseInst.h -> Req.h)
#include "NoC_sim/noc_utils.h"

namespace LLM_SIM_DRAM {
    class Req_t;
    using ReqPtr_t = std::shared_ptr<Req_t>;
}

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
        enum class WeightAction_t { FETCH_AND_COMPUTE, LOAD_ONLY, REUSE };
        explicit ArrayInst_t(ArrayMode_t mode, int row, int col, LLM_SIM_DRAM::ReqPtr_t req_ptr,
                             WeightAction_t action = WeightAction_t::FETCH_AND_COMPUTE, bool bf16 = false)
            : req_ptr(req_ptr), row(row), col(col), mode(mode), weight_action(action), bf16(bf16) {
            this->type_ = InstType_t::ARRAY;
        }
        
        const LLM_SIM_DRAM::ReqPtr_t req_ptr; // optional, only used for ARRAY instructions that directly access DRAM
        const int row;
        const int col;
        const ArrayMode_t mode;
        const WeightAction_t weight_action;
        const bool bf16; // Packed BF16 weights and BF16 input, FP32 accumulator/output.

        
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
            SILU_MUL = 7,
            NUM_OPS = 8
        };
        explicit VectorInst_t(VectorMode_t mode, int dim, bool standard_rms = false)
            : dim(dim), mode(mode), standard_rms(standard_rms) {
            this->type_ = InstType_t::VECTOR;
        }
        const int dim;
        const VectorMode_t mode;
        const bool standard_rms;

        // explicit VectorInst_t() { this->type_ = InstType_t::VECTOR; }
        
};
using VectorInstPtr_t = std::shared_ptr<VectorInst_t>;

// NoC Inst for Router
class NoCInst_t: public BaseInst_t {
    public:
        explicit NoCInst_t(int src_id, int dst_id, LLM_SIM_BUF::BaseAddrPtr_t src_buf, LLM_SIM_BUF::BaseAddrPtr_t dst_buf, int index, int length) : 
        src_id(src_id), dst_id(dst_id), dst_ids{dst_id}, src_buf(src_buf), dst_buf(dst_buf), index(index), length(length) { this->type_ = InstType_t::NOC; }
        explicit NoCInst_t(int src_id, std::vector<int> dst_ids, LLM_SIM_BUF::BaseAddrPtr_t src_buf, LLM_SIM_BUF::BaseAddrPtr_t dst_buf, int index, int length) :
        src_id(src_id), dst_id(dst_ids.empty() ? -1 : dst_ids.front()), dst_ids(std::move(dst_ids)), src_buf(src_buf), dst_buf(dst_buf), index(index), length(length) { this->type_ = InstType_t::NOC; }
        // NOC-specific members and methods
        const int src_id;
        // Legacy first-destination view retained for existing unit tests.
        const int dst_id;
        // One destination is a unicast.  Multiple destinations are a single
        // multicast packet; routers replicate it only where the XY paths fork.
        const std::vector<int> dst_ids;
        const LLM_SIM_BUF::BaseAddrPtr_t src_buf;
        const LLM_SIM_BUF::BaseAddrPtr_t dst_buf;
        const int index; 
        const int length;
        LLM_SIM_NOC::CastType cast_type; // unicast or multicast
        
        
        // maybe this inst will be designed as a blocking inst:...
        // enum class NoCMode_t {SEND, RECV, NUM_MODES};
        // NoCMode_t mode;
};
using NoCInstPtr_t = std::shared_ptr<NoCInst_t>;

// DMAInst 
// Warning: Integrate DRAM and NoC instruction in this version
class DMAInst_t: public BaseInst_t {
    public:
        // For DMA Normal instructions that do not directly correspond to DRAM accesses and we do not need to track them with a Req_t, we can use this constructor
        explicit DMAInst_t(LLM_SIM_BUF::BaseAddrPtr_t src, LLM_SIM_BUF::BaseAddrPtr_t dst, size_t length, size_t index) : 
        src_ptr(src), dst_ptr(dst), index(index), length(length){
            this->type_ = InstType_t::DMA;
        }
        // DMA-specific members and methods
        // e.g., source/destination addresses, transfer size, etc.
        const LLM_SIM_BUF::BaseAddrPtr_t src_ptr;
        const LLM_SIM_BUF::BaseAddrPtr_t dst_ptr;
        const size_t index;
        const size_t length;
};
using DMAInstPtr_t = std::shared_ptr<DMAInst_t>;



/*  
    These instruction types are not used right now
    They may be used in the next version of hardware
*/
/*
class DRAMInst_t: public BaseInst_t {
    public:
        explicit DRAMInst_t(std::string access_name, size_t length, bool is_read) : access_name(access_name), length(length), is_read(is_read) { this->type_ = InstType_t::DRAM; }
        // DRAM-specific members and methods
        const std::string access_name;
        const size_t length;
        const bool is_read; // true for read, false for write
};
using DRAMInstPtr_t = std::shared_ptr<DRAMInst_t>;
*/
}

#endif
