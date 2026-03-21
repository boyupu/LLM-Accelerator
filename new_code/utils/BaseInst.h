#ifndef LLM_SIM_BASEINST_H
#define LLM_SIM_BASEINST_H

#include <iostream>
#include <memory>
#include <string>
#include <systemc.h>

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
        int row;
        int col;
        std::string access_name;
        ArrayMode_t mode;

        explicit ArrayInst_t() { this->type_ = InstType_t::ARRAY; }
        explicit ArrayInst_t(ArrayMode_t mode, int row, int col) : mode(mode), row(row), col(col) {
            this->type_ = InstType_t::ARRAY;
        }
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
        int dim;
        VectorMode_t mode;

        explicit VectorInst_t() { this->type_ = InstType_t::VECTOR; }
        explicit VectorInst_t(VectorMode_t mode, int dim) : mode(mode), dim(dim) {
            this->type_ = InstType_t::VECTOR;
        }
};
using VectorInstPtr_t = std::shared_ptr<VectorInst_t>;



// DMAInst
class DMAInst_t: public BaseInst_t {
    public:
        explicit DMAInst_t() { this->type_ = InstType_t::DMA; }
        explicit DMAInst_t(size_t src, size_t dst, size_t length, size_t index) : 
        src(src), dst(dst), length(length), index(index) {
            this->type_ = InstType_t::DMA;
        }
        // DMA-specific members and methods
        // e.g., source/destination addresses, transfer size, etc.
        size_t src;
        size_t dst;
        size_t index;
        size_t length;
};
using DMAInstPtr_t = std::shared_ptr<DMAInst_t>;




}


#endif