#include "Router.h"
#include <climits>


template <typename T>
Router<T>::Router(sc_module_name name, int id) : sc_module(name), router_id(id) {
    SC_THREAD(send_thread);
    sensitive << clk.pos();
    SC_THREAD(recv_thread);
    sensitive << clk.pos();
}

// ── Sending path ─────────────────────────────────────────────────────────────
// Waits for both a NoCInst (routing/addressing info) and a Data payload to be
// available, then builds and forwards a Packet to the NoC.
// Runs independently from recv_thread – sending is never blocked by receiving.
template <typename T>
void Router<T>::send_thread() {
    while (true) {
        wait(); // posedge clk
        if (noc_inst_in.empty() || send_in_ports.num_available() == 0)
            continue;

        LLM_SIM_INST::NoCInstPtr_t inst_ptr;
        noc_inst_in.nb_read(inst_ptr);

        LLM_SIM_DATA::DataPtr_t<T> data_ptr;
        send_in_ports.nb_read(data_ptr);

        auto packet_ptr = data2packet(data_ptr, inst_ptr);
        if (!send_out_packet.nb_write(packet_ptr)) {
            SC_REPORT_WARNING("Router::send_thread", "send_out_packet FIFO full – packet dropped");
        }
    }
}

// ── Receiving path ───────────────────────────────────────────────────────────
// Waits for a Packet from the NoC.  While transferring the payload to the local
// core, drives router_busy with the destination buffer address so that
// MainCtrl / DMA can track data dependencies.  When idle, dst_addr_ptr == nullptr.
// Runs independently from send_thread – receiving is never blocked by sending.
template <typename T>
void Router<T>::recv_thread() {
    // Initialise busy to idle: no destination buffer in flight
    auto idle_busy = std::make_shared<LLM_SIM_BUSY::NoCBusy_t>();
    // idle_busy->busy == false, idle_busy->dst_addr_ptr == nullptr (default)
    router_busy.write(idle_busy);

    while (true) {
        wait(); // posedge clk
        if (recv_in_packet.empty())
            continue;

        LLM_SIM_NOC::PacketPtr_t<T> packet_ptr;
        recv_in_packet.nb_read(packet_ptr);

        // Advertise which local buffer this packet targets
        auto recv_busy = std::make_shared<LLM_SIM_BUSY::NoCBusy_t>();
        recv_busy->busy = true;
        recv_busy->dst_addr_ptr = packet_ptr->payload.dst_addr_ptr;
        router_busy.write(recv_busy);

        // Convert and forward to local FIFO.  Always wait() at least once so
        // the busy=true state is visible for a full clock period.  If the
        // downstream FIFO is full, stall cycle-by-cycle until it has room.
        auto data_ptr = packet2data(packet_ptr);
        do {
            wait();
        } while (!recv_out_ports.nb_write(data_ptr));

        // Transfer complete: back to idle (dst_addr_ptr == nullptr)
        router_busy.write(idle_busy);
    }
}

template <typename T>
LLM_SIM_NOC::PacketPtr_t<T> Router<T>::data2packet(
    const LLM_SIM_DATA::DataPtr_t<T>& data_ptr,
    const LLM_SIM_INST::NoCInstPtr_t& inst_ptr)
{
    auto packet_ptr = std::make_shared<LLM_SIM_NOC::Packet_t<T>>();
    packet_ptr->payload.data         = data_ptr->value;
    packet_ptr->payload.dst_addr_ptr = inst_ptr->dst_buf;
    packet_ptr->src_id               = router_id;
    packet_ptr->dst_ids              = {inst_ptr->dst_id};
    packet_ptr->flit_size            = static_cast<int>(sizeof(T) * data_ptr->value.size());
    packet_ptr->cast_type            = inst_ptr->cast_type;
    return packet_ptr;
}

template <typename T>
LLM_SIM_DATA::DataPtr_t<T> Router<T>::packet2data(
    const LLM_SIM_NOC::PacketPtr_t<T>& packet_ptr)
{
    auto data_ptr   = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
    data_ptr->value = packet_ptr->payload.data;
    data_ptr->size_ = {static_cast<int>(packet_ptr->payload.data.size())};
    return data_ptr;
}


// Template instantiation
template class Router<int>;
template class Router<float>;
