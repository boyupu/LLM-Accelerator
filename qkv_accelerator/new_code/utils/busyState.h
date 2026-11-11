#ifndef LLM_SIM_BUSYSTATE_H
#define LLM_SIM_BUSYSTATE_H
#include <iostream>
#include <vector>
#include <unordered_map>
#include <memory>
#include <string>
#include <systemc.h>

#include "utils/bufferAddr.h"
#include "utils/BaseInst.h"
// #include "NoC_sim/noc_utils.h"

namespace LLM_SIM_BUSY {
    class BaseBusy_t {
        public:
            bool busy;
            virtual ~BaseBusy_t() = default;
            virtual bool isBusy() const = 0;
            // Returns a deep-copied, independent instance of this busy state.
            // Always use clone() when storing a local prediction copy so that
            // in-place mutations by the module never corrupt the stored state.
            virtual std::shared_ptr<BaseBusy_t> clone() const = 0;
            friend inline void sc_trace(sc_core::sc_trace_file* tf, const BaseBusy_t& obj, const std::string& name) {
                sc_core::sc_trace(tf, obj.busy, name + ".busy");
            }
    };
    using BaseBusyPtr_t = std::shared_ptr<BaseBusy_t>;
    // sc_trace no-op for sc_in<BaseBusyPtr_t> / sc_out<BaseBusyPtr_t> ports
    inline void sc_trace(sc_core::sc_trace_file*, const BaseBusyPtr_t&, const std::string&) {}

    class ArrayBusy_t : public BaseBusy_t {
        public:
            explicit ArrayBusy_t(int id) : id_(id) { busy = false; }
            bool isBusy() const override { return busy; }
            std::shared_ptr<BaseBusy_t> clone() const override {
                return std::make_shared<ArrayBusy_t>(*this);
            }
            bool isBusy(LLM_SIM_BUF::ArrayAddrPtr_t addr_ptr) const {
                if(addr_ptr->getId() == id_ && busy) { // for simplicity, we can assume id 0 is for IS buffer, id 1 is for OS buffer, etc. In real design, we can have a more complex mapping
                    return busy; // if the array is busy, then all buffers are busy. In real design, we can track the busy state of each buffer separately.
                }
                return false;

            }
            friend inline void sc_trace(sc_core::sc_trace_file* tf, const ArrayBusy_t& obj, const std::string& name) {
                sc_core::sc_trace(tf, obj.busy, name + ".busy");
                sc_core::sc_trace(tf, obj.id_,  name + ".id");
            }
        private:
            const int id_;
    };
    using ArrayBusyPtr_t = std::shared_ptr<ArrayBusy_t>;
    // sc_trace no-op for sc_buffer<ArrayBusyPtr_t> (ADL finds this via ArrayBusy_t's namespace)
    inline void sc_trace(sc_core::sc_trace_file*, const ArrayBusyPtr_t&, const std::string&) {}

    class VectorBusy_t : public BaseBusy_t {
        public:
            explicit VectorBusy_t(int id) : id_(id) { busy = false; }
            bool isBusy() const override { return busy; }
            std::shared_ptr<BaseBusy_t> clone() const override {
                return std::make_shared<VectorBusy_t>(*this);
            }
            bool isBusy(LLM_SIM_BUF::VectorAddrPtr_t addr_ptr) const {
                if(addr_ptr->getId() == id_ && busy) { // for simplicity, we can assume id 0 is for IN buffer, id 1 is for WEIGHT buffer, etc. In real design, we can have a more complex mapping
                    return busy; // if the vector is busy, then all buffers are busy. In real design, we can track the busy state of each buffer separately.
                }
                return false;

            }
            friend inline void sc_trace(sc_core::sc_trace_file* tf, const VectorBusy_t& obj, const std::string& name) {
                sc_core::sc_trace(tf, obj.busy, name + ".busy");
                sc_core::sc_trace(tf, obj.id_,  name + ".id");
            }
        private:
            const int id_;
    };
    using VectorBusyPtr_t = std::shared_ptr<VectorBusy_t>;
    // sc_trace no-op for sc_buffer<VectorBusyPtr_t>
    inline void sc_trace(sc_core::sc_trace_file*, const VectorBusyPtr_t&, const std::string&) {}

    class DMABusy_t : public BaseBusy_t {
        public:
            explicit DMABusy_t() { busy = false; }
            bool isBusy() const override { return busy; }
            // Deep-copies busy flag and the full buf_busy_map so the clone is
            // entirely independent — mutations to either copy do not affect the other.
            std::shared_ptr<BaseBusy_t> clone() const override {
                return std::make_shared<DMABusy_t>(*this);
            }
            bool isBusy(LLM_SIM_BUF::BaseAddrPtr_t addr_ptr) const { // it can check every kind of buffer
                // casting to get module and buffer type
                if(busy)
                    return true;
                auto module_type = addr_ptr->getModuleType();
                switch (module_type) {
                    case LLM_SIM_BUF::ModuleType_t::ARRAY: {
                        auto array_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::ArrayAddr_t>(addr_ptr);
                        for(auto & [channel_id, inst_ptr] : buf_busy_map) {
                            if(inst_ptr->src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::ARRAY) {
                                auto src_array_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::ArrayAddr_t>(inst_ptr->src_ptr);
                                if(src_array_addr_ptr->getBufType() == array_addr_ptr->getBufType() && src_array_addr_ptr->getId() == array_addr_ptr->getId()) {
                                    return true;
                                }
                            }
                            if(inst_ptr->dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::ARRAY) {
                                auto dst_array_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::ArrayAddr_t>(inst_ptr->dst_ptr);
                                if(dst_array_addr_ptr->getBufType() == array_addr_ptr->getBufType() && dst_array_addr_ptr->getId() == array_addr_ptr->getId()) {
                                    return true;
                                }
                            }
                        }
                        break;
                    }
                    case LLM_SIM_BUF::ModuleType_t::VECTOR: {
                        auto vector_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::VectorAddr_t>(addr_ptr);
                        for(auto & [channel_id, inst_ptr] : buf_busy_map) {
                            if(inst_ptr->src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::VECTOR) {
                                auto src_vector_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::VectorAddr_t>(inst_ptr->src_ptr);
                                if(src_vector_addr_ptr->getBufType() == vector_addr_ptr->getBufType() && src_vector_addr_ptr->getId() == vector_addr_ptr->getId()) {
                                    return true;
                                }
                            }
                            if(inst_ptr->dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::VECTOR) {
                                auto dst_vector_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::VectorAddr_t>(inst_ptr->dst_ptr);
                                if(dst_vector_addr_ptr->getBufType() == vector_addr_ptr->getBufType() && dst_vector_addr_ptr->getId() == vector_addr_ptr->getId()) {
                                    return true;
                                }
                            }
                        }
                        break;
                    }
                    case LLM_SIM_BUF::ModuleType_t::DMA: {
                        auto dma_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::DMAAddr_t>(addr_ptr);
                        for(auto & [channel_id, inst_ptr] : buf_busy_map) {
                            if(inst_ptr->src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
                                auto src_dma_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::DMAAddr_t>(inst_ptr->src_ptr);
                                if(src_dma_addr_ptr->getBufType() == dma_addr_ptr->getBufType()) {
                                    return true;
                                }
                            }
                            if(inst_ptr->dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
                                auto dst_dma_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::DMAAddr_t>(inst_ptr->dst_ptr);
                                if(dst_dma_addr_ptr->getBufType() == dma_addr_ptr->getBufType()) {
                                    return true;
                                }
                            }
                        }
                        break;
                    }
                     case LLM_SIM_BUF::ModuleType_t::DRAM: {
                        auto dram_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::DRAMAddr_t>(addr_ptr);
                        for(auto & [channel_id, inst_ptr] : buf_busy_map) {
                            if(inst_ptr->src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DRAM) {
                                auto src_dram_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::DRAMAddr_t>(inst_ptr->src_ptr);
                                if(src_dram_addr_ptr->getBufType() == dram_addr_ptr->getBufType()) {
                                    return true;
                                }
                            }
                            if(inst_ptr->dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DRAM) {
                                auto dst_dram_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::DRAMAddr_t>(inst_ptr->dst_ptr);
                                if(dst_dram_addr_ptr->getBufType() == dram_addr_ptr->getBufType()) {
                                    return true;
                                }
                            }
                        }
                        break;
                    }
                    case LLM_SIM_BUF::ModuleType_t::NOC: {
                        auto noc_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::NocAddr_t>(addr_ptr);
                        for(auto & [channel_id, inst_ptr] : buf_busy_map) {
                            if(inst_ptr->src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::NOC) {
                                auto src_noc_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::NocAddr_t>(inst_ptr->src_ptr);
                                if(src_noc_addr_ptr->getBufType() == noc_addr_ptr->getBufType()) {
                                    return true;
                                }
                            }
                            if(inst_ptr->dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::NOC) {
                                auto dst_noc_addr_ptr = std::dynamic_pointer_cast<LLM_SIM_BUF::NocAddr_t>(inst_ptr->dst_ptr);
                                if(dst_noc_addr_ptr->getBufType() == noc_addr_ptr->getBufType()) {
                                    return true;
                                }
                            }
                        }
                        break;
                    }
                    default: {
                        std::cerr << "Unknown module type in DMABusy_t::isBusy" << std::endl;
                        return true; // treat unknown module type as busy to be safe
                    }
                }

                return false;

            }
            std::unordered_map<int, LLM_SIM_INST::DMAInstPtr_t> buf_busy_map;
            friend inline void sc_trace(sc_core::sc_trace_file* tf, const DMABusy_t& obj, const std::string& name) {
                sc_core::sc_trace(tf, obj.busy, name + ".busy");
            }
    };
    using DMABusyPtr_t = std::shared_ptr<DMABusy_t>;
    // sc_trace no-op for sc_buffer<DMABusyPtr_t>
    inline void sc_trace(sc_core::sc_trace_file*, const DMABusyPtr_t&, const std::string&) {}


    
    /* Redundant busy states for connecting ports */
    class DRAMBusy_t : public BaseBusy_t { // just a redundant busy state for connecting ports
        public:
            explicit DRAMBusy_t() { busy = false; }
            bool isBusy() const override { 
                return num_reqs() > 0; // if there are pending DRAM reqs, then it's busy. In real design, we can have more complex logic to determine busy state based on the reqs (e.g., check if the reqs are for the same bank/partition to determine if the DRAM is busy or not)
             }
            std::shared_ptr<BaseBusy_t> clone() const override {
                return std::make_shared<DRAMBusy_t>(*this);
            }
            int num_reqs() const {
                return pending_reqs.size();
            }
            friend inline void sc_trace(sc_core::sc_trace_file* tf, const DRAMBusy_t& obj, const std::string& name) {
                sc_core::sc_trace(tf, obj.busy, name + ".busy");
            }
            std::vector<LLM_SIM_DRAM::ReqPtr_t> pending_reqs = {}; // track pending DRAM reqs for more complex busy logic in the future (e.g., if we want to track busy state of each bank/partition separately, we can check the reqs' addresses to determine which bank/partition is busy)
    };
    using DRAMBusyPtr_t = std::shared_ptr<DRAMBusy_t>;

    // This Busy State type will be used in for compatability with the old version design
    class NoCBusy_t : public BaseBusy_t {
        public:
            explicit NoCBusy_t() { busy = false; }
            bool isBusy() const override { return busy; }
            std::shared_ptr<BaseBusy_t> clone() const override {
                return std::make_shared<NoCBusy_t>(*this);
            }
            bool isBusy(LLM_SIM_BUF::BaseAddrPtr_t addr_ptr) const { // it can check every kind of buffer
                // For simplicity, we assume the NoC is shared by all buffers and any access to NoC causes the whole NoC to be busy. In real design, we can track the busy state of each channel/partition of the NoC separately.
                return num_pending_insts() > 0;
            }
            int num_pending_insts() const {
                return pending_noc_insts.size();
            }
            friend inline void sc_trace(sc_core::sc_trace_file* tf, const NoCBusy_t& obj, const std::string& name) {
                sc_core::sc_trace(tf, obj.busy, name + ".busy");
            }
            LLM_SIM_BUF::BaseAddrPtr_t dst_addr_ptr; // packet dst buffer addr
            std::vector<LLM_SIM_INST::NoCInstPtr_t> pending_noc_insts; // track pending NoC insts for more complex busy logic in the future (e.g., if we want to track busy state of each channel/partition of the NoC separately, we can check the insts' dst_addr_ptr to determine which channel/partition is busy)  
    };
    using NoCBusyPtr_t = std::shared_ptr<NoCBusy_t>;
}
#endif