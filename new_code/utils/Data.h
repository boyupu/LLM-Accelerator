#ifndef LLM_SIM_DATA_H
#define LLM_SIM_DATA_H

#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <stdint.h>
#include <systemc.h>

/*
    Actually, this is a Data Struct for recording data value and data id
*/


namespace LLM_SIM_DATA{
template <typename T>
    class Data_t {
        public:
            // constructors
            explicit Data_t() {}
            explicit Data_t(uint64_t v) : id(v) {}
            // member variables
            uint64_t id = 0; // unique identifier for the data instance
            std::vector<T> value = {};
            std::vector<uint16_t> packed_bf16; // Array weight packets; never expanded in DRAM transport.
            std::vector<int> size_;
            std::vector<int> size() const { return size_; }
    };
    template <typename T>
    using DataPtr_t = std::shared_ptr<Data_t<T>>;

    // View classes: provide multi-dimensional read/write access to the flat 1D vector in Data_t
    template <typename T>
    class View2D {
    public:
        View2D(Data_t<T>& data) : data_(data) {
            if (data_.size_ != 2) {
                throw std::runtime_error("View2D: data size_ must have exactly 2 dimensions.");
            }
            if (static_cast<size_t>(data_.size_[0] * data_.size_[1]) != data_.value.size()) {
                throw std::runtime_error("View2D: dimension mismatch with data size.");
            }
        }
        T& operator()(int i, int j) {
            return data_.value[i * data_.size_[1] + j];
        }
        const T& operator()(int i, int j) const {
            return data_.value[i * data_.size_[1] + j];
        }
        int dim(int axis) const { return data_.size_.at(axis); }
        std::vector<int> size() const { return data_.size_; }
    private:
        Data_t<T>& data_;
    };

    template <typename T>
    class View3D {
    public:
        View3D(Data_t<T>& data) : data_(data) {
            if (data_.size_ != 3) {
                throw std::runtime_error("View3D: data size_ must have exactly 3 dimensions.");
            }
            if (static_cast<size_t>(data_.size_[0] * data_.size_[1] * data_.size_[2]) != data_.value.size()) {
                throw std::runtime_error("View3D: dimension mismatch with data size.");
            }
        }
        T& operator()(int i, int j, int k) {
            return data_.value[(i * data_.size_[1] + j) * data_.size_[2] + k];
        }
        const T& operator()(int i, int j, int k) const {
            return data_.value[(i * data_.size_[1] + j) * data_.size_[2] + k];
        }
        int dim(int axis) const { return data_.size_.at(axis); }
        std::vector<int> size() const { return data_.size_; }
    private:
        Data_t<T>& data_;
    };

    template <typename T>
    class View4D {
    public:
        View4D(Data_t<T>& data) : data_(data) {
            if (data_.size_ != 4) {
                throw std::runtime_error("View4D: data size_ must have exactly 4 dimensions.");
            }
            if (static_cast<size_t>(data_.size_[0] * data_.size_[1] * data_.size_[2] * data_.size_[3]) != data_.value.size()) {
                throw std::runtime_error("View4D: dimension mismatch with data size.");
            }
        }
        T& operator()(int i, int j, int k, int l) {
            return data_.value[((i * data_.size_[1] + j) * data_.size_[2] + k) * data_.size_[3] + l];
        }
        const T& operator()(int i, int j, int k, int l) const {
            return data_.value[((i * data_.size_[1] + j) * data_.size_[2] + k) * data_.size_[3] + l];
        }
        int dim(int axis) const { return data_.size_.at(axis); }
        std::vector<int> size() const { return data_.size_; }
    private:
        Data_t<T>& data_;
    };

    // ── sc_trace no-op: placed in LLM_SIM_DATA so ADL finds it when
    // sc_in/sc_out<DataPtr_t<T>> is instantiated (two-phase lookup, phase 2).
    template <typename T>
    inline void sc_trace(sc_core::sc_trace_file*,
                         const DataPtr_t<T>&,
                         const std::string&) {}

} // namespace LLM_SIM_DATA

#endif
