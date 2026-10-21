#ifndef LLM_SIM_SHARED_BANDWIDTH_H
#define LLM_SIM_SHARED_BANDWIDTH_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <systemc.h>

namespace LLM_SIM_DRAM {
// SystemC processes run cooperatively. reserve() never yields, so reservations
// from all cores and both read/write paths use one non-overlapping data bus.
// Base request latency may overlap; whole transfers are served FCFS when ready.
class SharedBandwidth {
public:
    SharedBandwidth(double bytes_per_cycle, sc_time period)
        : bytes_per_cycle_(bytes_per_cycle), period_(period) {
        if (!std::isfinite(bytes_per_cycle) || bytes_per_cycle <= 0 || period <= SC_ZERO_TIME)
            throw std::invalid_argument("Invalid shared DRAM bandwidth/clock");
    }

    uint64_t reserve(size_t bytes, bool read) {
        const uint64_t now = static_cast<uint64_t>(sc_time_stamp() / period_);
        const uint64_t transfer = static_cast<uint64_t>(std::ceil(bytes / bytes_per_cycle_));
        const uint64_t start = std::max(now, next_free_cycle_);
        next_free_cycle_ = start + transfer;
        queued_cycles_ += start - now;
        service_cycles_ += transfer;
        bytes_ += bytes;
        ++requests_;
        if (read) read_bytes_ += bytes; else write_bytes_ += bytes;
        return start - now + transfer;
    }

    uint64_t requests() const { return requests_; }
    uint64_t bytes() const { return bytes_; }
    uint64_t readBytes() const { return read_bytes_; }
    uint64_t writeBytes() const { return write_bytes_; }
    uint64_t queuedCycles() const { return queued_cycles_; }
    uint64_t serviceCycles() const { return service_cycles_; }

private:
    double bytes_per_cycle_;
    sc_time period_;
    uint64_t next_free_cycle_ = 0, requests_ = 0, bytes_ = 0;
    uint64_t read_bytes_ = 0, write_bytes_ = 0;
    uint64_t queued_cycles_ = 0, service_cycles_ = 0;
};
}
#endif
