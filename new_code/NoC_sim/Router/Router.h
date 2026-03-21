#ifndef LLM_SIM_ROUTER_H
#define LLM_SIM_ROUTER_H

#include <iostream>
#include <systemc.h>
#include <vector>
#include <queue>
#include <memory>

#include "noc_utils.h"
#include "noc_param.h"
#include "fifo.h"
#include "rdyvld.h"

namespace LLM_SIM_NOC {

// Forward declaration
class CongestionModel;

template <typename T>
class Router : public sc_module {
    public:
        // Constructor
        Router(sc_module_name name, int id);
        // IO PORTS
        // clk and resest signals
        sc_in_clk SC_NAMED(clk);
        sc_in<bool> SC_NAMED(rst_n);
        
        sc_vector<fifo_in<LLM_SIM_NOC::Packet<T>>> SC_NAMED(router_in_packet_fifos, LLM_SIM_NOC::DIR::NUM_DIR);
        sc_vector<fifo_out<LLM_SIM_NOC::Packet<T>>> SC_NAMED(router_out_packet_fifos, LLM_SIM_NOC::DIR::NUM_DIR);
        fifo_in<LLM_SIM_NOC::Credit> SC_NAMED(router_in_credit_fifo);
        fifo_out<LLM_SIM_NOC::Credit> SC_NAMED(router_out_credit_fifo);



    private:
        const int router_id;
        double interval_start;
        double interval_end;
        double contention_interval;

        void trace_packet();
        double compute_latency();
};

} // namespace LLM_SIM_NOC

#endif