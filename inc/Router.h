#ifndef CBI_ROUTER_H__
#define CBI_ROUTER_H_
#include "Params.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <systemc.h>
#include <vector>

/*
 * Router (full-duplex: send_fsm + recv_fsm)
 * ----------------------------------------------------------------------------
 * 【本版本重點】
 *  - multicast 改成「真正 multicast」：只送 1 個 is_mcast cmd + 只注入 1 份
 * payload
 *  - 不再在 Router 端展開成多次 unicast（不再複製 num 份 payload 進 NoC）
 *
 *  前提：你的 NoC.h 必須支援 is_mcast + mcast_dsts[]，並且會在 NoC
 * 內部複製投遞。
 */

template <typename T> class Router : public sc_core::sc_module {
public:
  sc_core::sc_in<bool> clk;

  // =========================================================================
  // Controller -> Router
  // =========================================================================
  sc_core::sc_in<bool> start;   // one-pulse
  sc_core::sc_in<bool> is_send; // 1=SEND, 0=RECV

  sc_core::sc_in<sc_dt::sc_uint<4>> src_buf;
  sc_core::sc_in<sc_dt::sc_uint<4>> dst_buf;
  sc_core::sc_in<sc_dt::sc_uint<16>> src_idx;
  sc_core::sc_in<sc_dt::sc_uint<16>> dst_idx;
  sc_core::sc_in<sc_dt::sc_uint<16>> length;

  // local coordinate
  sc_core::sc_in<sc_dt::sc_uint<5>> src_x;
  sc_core::sc_in<sc_dt::sc_uint<5>> src_y;

  // unicast dest coordinate
  sc_core::sc_in<sc_dt::sc_uint<5>> dst_x;
  sc_core::sc_in<sc_dt::sc_uint<5>> dst_y;

  // =========================================================================
  // Multicast extension (Controller -> Router)
  // =========================================================================
  static constexpr int MAX_MCAST_DESTS = CBI::Router::MAX_MCAST_DESTS;

  sc_core::sc_in<bool> is_mcast;
  sc_core::sc_in<sc_dt::sc_uint<7>> mcast_num;

  sc_core::sc_in<sc_dt::sc_uint<5>> mcast_dst_x[MAX_MCAST_DESTS];
  sc_core::sc_in<sc_dt::sc_uint<5>> mcast_dst_y[MAX_MCAST_DESTS];
  sc_core::sc_in<sc_dt::sc_uint<4>> mcast_dst_buf[MAX_MCAST_DESTS];
  sc_core::sc_in<sc_dt::sc_uint<16>> mcast_dst_idx[MAX_MCAST_DESTS];

  // =========================================================================
  // Busy/Done
  // =========================================================================
  sc_core::sc_out<bool> Router_send_busy;
  sc_core::sc_out<bool> Router_send_done;
  sc_core::sc_out<bool> Router_recv_busy;
  sc_core::sc_out<bool> Router_recv_done;

  // =========================================================================
  // RECV dst-buf handshake (Router -> Core_Controller)
  // =========================================================================
  sc_core::sc_out<sc_dt::sc_uint<4>> recv_dst_buf;
  sc_core::sc_out<bool> recv_dst_buf_valid;
  sc_core::sc_in<bool> recv_buf_grant;

  // =========================================================================
  // Local buffers
  // =========================================================================
  std::array<sc_core::sc_vector<sc_core::sc_signal<T>> *, 12> bufs;

  // shadow write (recv path writes shadow; Tcore commits later)
  std::array<std::vector<T> *, 12> shadow_bufs;

  // =========================================================================
  // NoC FIFOs
  // =========================================================================
  sc_core::sc_fifo_out<NocCmd<T>> Router_cmd_out;
  sc_core::sc_fifo_in<NocCmd<T>> Router_cmd_in;
  sc_core::sc_fifo_out<T> Router_data_out;
  sc_core::sc_fifo_in<T> Router_data_in;

  SC_HAS_PROCESS(Router);

  Router(sc_core::sc_module_name name, int dram_cols);

private:
  int dram_cols_;
  static constexpr int NOC_LANES = CBI::Router::NOC_LANES;

  // SEND payload with cycle cost
  void send_payload_chunked(sc_core::sc_vector<sc_core::sc_signal<T>> *src_vec,
                            uint16_t base, uint16_t len);

  // SEND FSM
  void send_fsm();

  // RECV FSM
  void recv_fsm();

  // SEND unicast: local SRAM -> NoC
  void do_send_unicast();

  // SEND multicast (native): local SRAM -> NoC
  void do_send_multicast_native();

  // RECV: NoC -> local SRAM (write shadow, Tcore commits)
  void do_recv(const NocCmd<T> &cmd);
};
#endif