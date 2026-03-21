// /home/wilson/SystemC/include/Tcore.h
#ifndef CBI_TCORE_H
#define CBI_TCORE_H

#include "ArrayUnit.h"
#include "MainCtrl.h"
#include "DMA.h"
#include "Params.h"
#include "Router.h"
#include "VectorUnit.h"
#include "utils.h"
#include <sstream>

#include <array>
#include <memory>
#include <string>
#include <sysc/kernel/sc_simcontext.h>
#include <sysc/kernel/sc_time.h>
#include <sysc/utils/sc_report.h>
#include <systemc.h>
#include <vector> // 為了 std::vector

/*
 * Git & Build 快速備忘（僅註解，不影響邏輯）
 * ------------------------------------------------------------
 *   git switch wilson
 *   git add .
 *   git commit -m "1018_test_vector"
 *   git push -u origin wilson
 *
 *   cd /home/wilson/SystemC/test_tool
 *   rm -rf build
 *   cmake -S . -B build
 *   cmake --build build -j
 *   ./build/test_array
 */

/**
 * Tcore (wiring + same-cycle arbitration, no behavior)
 * --------------------------------------------------------------------------
 * 內含：3×DMA, 1×Array, 1×Vector(2048), 1×Core_Controller, 1×Router
 */

template <typename T>
class Tcore : public sc_core::sc_module {
public:
  // ===== Runtime Parameters =====
  const int dram_rows_;
  const int dram_cols_;

  // ===== Buffer 索引常數（使用 Params.h）=====
  static constexpr int BUF_ARRAY_IN = CBI::Buffer::ARRAY_IN;
  static constexpr int BUF_ARRAY_OUT = CBI::Buffer::ARRAY_OUT;
  static constexpr int BUF_VEC_IN = CBI::Buffer::VEC_IN;
  static constexpr int BUF_VEC_W = CBI::Buffer::VEC_W;
  static constexpr int BUF_VEC_OUT = CBI::Buffer::VEC_OUT;
  static constexpr int BUF_K = CBI::Buffer::K;
  static constexpr int BUF_V = CBI::Buffer::V;
  static constexpr int BUF_Q_SV = CBI::Buffer::Q_SV;
  static constexpr int BUF_RMS = CBI::Buffer::RMS;
  static constexpr int NUM_BUFS = CBI::Buffer::NUM_BUFS;
  static constexpr int NUM_DMA_CH = CBI::DMA::NUM_CHANNELS;

  // ===== Ports =====
  sc_core::sc_in<bool> clk;

  // ---- DRAM / Hub 介面（對外）----
  sc_core::sc_fifo_out<MemRowReadReq<T>> Tcore_rd_req; // → Hub/DRAM
  sc_core::sc_fifo_in<T> Tcore_rd_data;                // ← Hub/DRAM

  sc_core::sc_fifo_out<MemRowWriteReq<T>> Tcore_wr_req; // → Hub/DRAM
  sc_core::sc_fifo_out<T> Tcore_wr_data;                // → Hub/DRAM
  sc_core::sc_fifo_in<bool> Tcore_wr_done;              // ← Hub/DRAM

  // ===== 子模組 =====
  // ★ 3 個 DMA channel：dma[0], dma[1], dma[2]
  DMA_Controller<T> *dma[NUM_DMA_CH]{};
  Array<T> *array{nullptr};
  Vector<T> *vector_unit{nullptr};
  Core_Controller *controller{nullptr};
  Router<T> *router{nullptr};

  /*
    bufs (array)
      ├── bufs[0] → unique_ptr → sc_vector<sc_signal<T>> (2048)
      ├── ...
      └── bufs[11]
  */
  std::array<std::unique_ptr<sc_core::sc_vector<sc_core::sc_signal<T>>>,
             NUM_BUFS>
      bufs;

  // ===== 內部 FIFO：供 Array / DMA 與仲裁器連接（讀通道）=====
  sc_core::sc_fifo<MemRowReadReq<T>> fifo_array_rd_req{32};

  // ★ 多 DMA：每個 DMA 各有一個 read-req/read-data FIFO
  sc_core::sc_fifo<MemRowReadReq<T>> fifo_dma_rd_req[NUM_DMA_CH]{
      sc_core::sc_fifo<MemRowReadReq<T>>(32),
      sc_core::sc_fifo<MemRowReadReq<T>>(32),
      sc_core::sc_fifo<MemRowReadReq<T>>(32)};
  sc_core::sc_fifo<T> fifo_array_rd_data{128};
  sc_core::sc_fifo<T> fifo_dma_rd_data[NUM_DMA_CH]{sc_core::sc_fifo<T>(128),
                                                   sc_core::sc_fifo<T>(128),
                                                   sc_core::sc_fifo<T>(128)};

  // ===== 內部 FIFO：DMA 寫入通道（write req / write data / write done）=====
  sc_core::sc_fifo<MemRowWriteReq<T>> fifo_dma_wr_req[NUM_DMA_CH]{
      sc_core::sc_fifo<MemRowWriteReq<T>>(32),
      sc_core::sc_fifo<MemRowWriteReq<T>>(32),
      sc_core::sc_fifo<MemRowWriteReq<T>>(32)};
  sc_core::sc_fifo<T> fifo_dma_wr_data[NUM_DMA_CH]{sc_core::sc_fifo<T>(128),
                                                   sc_core::sc_fifo<T>(128),
                                                   sc_core::sc_fifo<T>(128)};
  sc_core::sc_fifo<bool> fifo_dma_wr_done[NUM_DMA_CH]{
      sc_core::sc_fifo<bool>(32), sc_core::sc_fifo<bool>(32),
      sc_core::sc_fifo<bool>(32)};

  // ===== 對外觀察 =====
  sc_core::sc_out<bool> all_done; // Core_Controller 全部結束

  // ===== 內部控制信號：Controller ←→ Vector/Array/DMA =====
  // Vector
  sc_core::sc_signal<bool> sig_vector_start, sig_vector_busy, sig_vector_done;
  sc_core::sc_signal<int> sig_vector_mode, sig_vector_DIM;
  sc_core::sc_signal<int> sig_vector_step;

  // Array
  sc_core::sc_signal<bool> sig_array_start, sig_array_busy, sig_array_done;
  sc_core::sc_signal<int> sig_array_mode, sig_array_DIM, sig_array_REPEAT;
  sc_core::sc_signal<int> sig_array_WEIGHT_ADDR, sig_array_FIR_ADDR,
      sig_array_SEC_ADDR;
  sc_core::sc_signal<int> sig_array_head_num;
  sc_core::sc_signal<int> sig_seq_len;

  // DMA（多通道）
  sc_core::sc_signal<bool> sig_dma_start[NUM_DMA_CH];
  sc_core::sc_signal<bool> sig_dma_busy[NUM_DMA_CH];
  sc_core::sc_signal<bool> sig_dma_done[NUM_DMA_CH];
  sc_core::sc_signal<sc_dt::sc_uint<5>> sig_dma_src_sel[NUM_DMA_CH];
  sc_core::sc_signal<sc_dt::sc_uint<5>> sig_dma_dst_sel[NUM_DMA_CH];
  sc_core::sc_signal<int> sig_dma_src_idx[NUM_DMA_CH];
  sc_core::sc_signal<int> sig_dma_dst_idx[NUM_DMA_CH];
  sc_core::sc_signal<int> sig_dma_length[NUM_DMA_CH];

  // ===== NoC / Router 介面 =====
  sc_core::sc_signal<sc_dt::sc_uint<5>> tcore_x;
  sc_core::sc_signal<sc_dt::sc_uint<5>> tcore_y;

  sc_core::sc_fifo_in<NocCmd<T>> noc_cmd_in;
  sc_core::sc_fifo_out<NocCmd<T>> noc_cmd_out;
  sc_core::sc_fifo_in<T> noc_data_in;
  sc_core::sc_fifo_out<T> noc_data_out;

  // Controller ←→ Router: 基本控制
  sc_core::sc_signal<bool> sig_Router_start;
  sc_core::sc_signal<bool> sig_Router_is_send;
  sc_core::sc_signal<sc_dt::sc_uint<4>> sig_Router_src_buf;
  sc_core::sc_signal<sc_dt::sc_uint<4>> sig_Router_dst_buf;
  sc_core::sc_signal<sc_dt::sc_uint<16>> sig_Router_src_idx;
  sc_core::sc_signal<sc_dt::sc_uint<16>> sig_Router_dst_idx;
  sc_core::sc_signal<sc_dt::sc_uint<16>> sig_Router_length;
  sc_core::sc_signal<sc_dt::sc_uint<5>> sig_Router_dst_x;
  sc_core::sc_signal<sc_dt::sc_uint<5>> sig_Router_dst_y;

  // ===== Multicast extension (Controller -> Router) =====
  static constexpr int MAX_MCAST_DESTS = CBI::Router::MAX_MCAST_DESTS;

  sc_core::sc_signal<bool> sig_Router_is_mcast;
  sc_core::sc_signal<sc_dt::sc_uint<7>> sig_Router_mcast_num;

  sc_core::sc_signal<sc_dt::sc_uint<5>> sig_Router_mcast_dst_x[MAX_MCAST_DESTS];
  sc_core::sc_signal<sc_dt::sc_uint<5>> sig_Router_mcast_dst_y[MAX_MCAST_DESTS];
  sc_core::sc_signal<sc_dt::sc_uint<4>>
      sig_Router_mcast_dst_buf[MAX_MCAST_DESTS];
  sc_core::sc_signal<sc_dt::sc_uint<16>>
      sig_Router_mcast_dst_idx[MAX_MCAST_DESTS];

  // 新版 Router：SEND / RECV 各一組 busy/done
  sc_core::sc_signal<bool> sig_Router_send_busy;
  sc_core::sc_signal<bool> sig_Router_send_done;
  sc_core::sc_signal<bool> sig_Router_recv_busy;
  sc_core::sc_signal<bool> sig_Router_recv_done;

  // 新版 Router RECV：回報 dst_buf + valid + grant
  sc_core::sc_signal<sc_dt::sc_uint<4>> sig_Router_recv_dst_buf;
  sc_core::sc_signal<bool> sig_Router_recv_dst_valid;
  sc_core::sc_signal<bool> sig_Router_recv_buf_grant;

  // ===== 監測輸出 =====
  sc_core::sc_out<bool> mon_vector_busy{"mon_vector_busy"};
  sc_core::sc_out<bool> mon_array_busy{"mon_array_busy"};
  sc_core::sc_out<bool> mon_dma_busy{"mon_dma_busy"};
  // sc_core::sc_out<bool> mon_Router_busy{
  //     "mon_Router_busy"}; // Router busy monitor (send || recv)

  sc_core::sc_out<bool> mon_Router_send_busy{"mon_Router_send_busy"};
  sc_core::sc_out<bool> mon_Router_recv_busy{"mon_Router_recv_busy"};

  // ===== shadow buffers =====
  // DMA / Router 都只寫 shadow，真正的 sc_signal 由 update_real_bufs 統一寫入
  std::vector<std::vector<T>> shadow_dma_buf;
  std::vector<std::vector<T>> shadow_router_buf;

  SC_HAS_PROCESS(Tcore);

  // Constructor declaration
  Tcore(sc_core::sc_module_name name, int x, int y, int dram_rows, int dram_cols,
        const std::string &csv_path = "/home/wilson/SystemC/ISA/Tcore0.csv");

private:
  // DRAM owner：
  //   -2 = ARRAY
  //   -1 = NONE
  //   0..NUM_DMA_CH-1 = DMA ch
  int dram_owner_{-1};
  // Write path owner：
  //   -1 = NONE
  //   0..NUM_DMA_CH-1 = DMA ch
  int wr_owner_{-1};

  // Private member function declarations
  void route_rd_req();
  void route_rd_data();
  void relay_monitors();
  void route_wr_req();
  void route_wr_data();
  void route_wr_done();
  void update_real_bufs();
};

#endif // TCORE_H