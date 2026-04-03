#ifndef LLM_SIM_ROUTER_H
#define LLM_SIM_ROUTER_H

#include <iostream>
#include <systemc.h>
#include <vector>
#include <queue>
#include <memory>

#include "NoC_sim/noc_utils.h"
#include "noc_param.h"
#include "utils/fifo.h"
#include "utils/buffer.h"
#include "utils/Data.h"
#include "utils/bufferAddr.h"
#include "utils/TransChannel.h"
#include "utils/busyState.h"


template <typename T>
class Router : public sc_module {
    public:
        // Constructor
        Router(sc_module_name name, int id);
        // IO PORTS
        // clk and resest signals
        sc_in_clk SC_NAMED(clk);
        // sending ports
        sc_fifo_in<LLM_SIM_DATA::DataPtr_t<T>> send_in_ports; // from local core
        sc_fifo_out<LLM_SIM_NOC::PacketPtr_t<T>> send_out_packet; // to NoC
        // receiving ports
        fifo_in<LLM_SIM_NOC::PacketPtr_t<T>> recv_in_packet;    // from NoC
        sc_fifo_out<LLM_SIM_DATA::DataPtr_t<T>> recv_out_ports; // to local core
        buffer_in<LLM_SIM_INST::NoCInstPtr_t> noc_inst_in;
        // busy state
        sc_out<LLM_SIM_BUSY::NoCBusyPtr_t> router_busy;

    private:
        const int router_id;
        void send_thread();  // sends Data+NoCInst → Packet to NoC (independent)
        void recv_thread();  // receives Packet from NoC → Data to local core,
                             // drives router_busy: dst_addr_ptr during transfer,
                             // nullptr when idle
        // helper functions
        LLM_SIM_NOC::PacketPtr_t<T> data2packet(const LLM_SIM_DATA::DataPtr_t<T>& data_ptr,
                                                const LLM_SIM_INST::NoCInstPtr_t& inst_ptr);
        LLM_SIM_DATA::DataPtr_t<T> packet2data(const LLM_SIM_NOC::PacketPtr_t<T>& packet_ptr);
};


#endif