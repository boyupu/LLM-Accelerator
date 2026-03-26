#ifndef LLM_SIM_BUSYSTATE_H
#define LLM_SIM_BUSYSTATE_H
#include <iostream>
#include <vector>
#include <unordered_map>
#include <memory>
#include <string>
#include <systemc.h>

#include "bufferAddr.h"
#include "BaseInst.h"

namespace LLM_SIM_BUSY {
    class BaseBusy_t {
        public:
            bool busy;
            virtual ~BaseBusy_t() = default;
            virtual bool isBusy() const = 0;
    };
    using BaseBusyPtr_t = std::shared_ptr<BaseBusy_t>;

    class ArrayBusy_t : public BaseBusy_t {
        public:
            explicit ArrayBusy_t() { busy = false; }
            bool isBusy() const override { return busy; }
    };
    using ArrayBusyPtr_t = std::shared_ptr<ArrayBusy_t>;

    class VectorBusy_t : public BaseBusy_t {
        public:
            explicit VectorBusy_t() { busy = false; }
            bool isBusy() const override { return busy; }
    };
    using VectorBusyPtr_t = std::shared_ptr<VectorBusy_t>;

    class DMABusy_t : public BaseBusy_t {
        public:
            explicit DMABusy_t() { busy = false; }
            bool isBusy() const override { return busy; }
            bool isBusy(BaseAddrPtr_t addr_ptr) const {
                for(const auto& [addr, inst] : buf_busy_map) {
                    if(addr_ptr->overlaps(addr)) {
                        return true;
                    }
                }
                return false;
            }
        private:
            std::unordered_map<int, DMAInstPtr_t> buf_busy_map;
    };
    using DMABusyPtr_t = std::shared_ptr<DMABusy_t>;
}
#endif