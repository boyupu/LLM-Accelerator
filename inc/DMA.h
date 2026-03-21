#ifndef CBI_DMA_CONTROLLER_H
#define CBI_DMA_CONTROLLER_H

#include "Params.h"
#include "utils.h"
#include <algorithm> // std::min
#include <array>
#include <cstdint> // std::uint32_t, std::uint64_t
#include <sstream> // std::ostringstream
#include <systemc.h>
#include <vector> // std::vector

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
 * DMA_Controller
 *
 * 支援的 buffer 索引（建議對照；實際大小以 bufs_.size() 為準）：
 *  - 舊版固定 12 組：0..11 依序為
 *      0:IN0, 1:W0, 2:OUT0,
 *      3:IN1, 4:W1, 5:OUT1,
 *      6:IN2, 7:W2, 8:OUT2,
 *      9:IN3, 10:W3, 11:OUT3
 *  - 擴充 14 組：額外
 *      12:ArrayInput(2048), 13:ArrayOutput(2048)
 *  - 通用 N 組：由呼叫端（例如 Tcore）以 std::vector 傳入（順序自訂）
 *
 * 特殊常數：
 *  - 31: SEL_MEM (DRAM 端)
 *
 * I/O 規範：
 *  - MEM<->BUF：length 表示「row 數」，每 row = DRAM_COLS 個元素
 *  - BUF->BUF ：length 表示「元素數」
 *  - src_idx/dst_idx：
 *      * 若端點為 BUF：為 buffer 的「元素起始索引」（非 row）
 *      * 若端點為 MEM：為 DRAM 的「row 起始索引」
 */

// ====== 新增：報告輔助巨集（不改時序/行為，只改訊息內容）======
#define DMA_REPORT_INFO(expr_stream)                                           \
  do {                                                                         \
    std::ostringstream __oss;                                                  \
    __oss << expr_stream << " | t=" << sc_core::sc_time_stamp();               \
    SC_REPORT_INFO(name(), __oss.str().c_str());                               \
  } while (0)

#define DMA_REPORT_WARNING(expr_stream)                                        \
  do {                                                                         \
    std::ostringstream __oss;                                                  \
    __oss << expr_stream << " | t=" << sc_core::sc_time_stamp();               \
    SC_REPORT_WARNING(name(), __oss.str().c_str());                            \
  } while (0)

#define DMA_REPORT_ERROR(expr_stream)                                          \
  do {                                                                         \
    std::ostringstream __oss;                                                  \
    __oss << expr_stream << " | t=" << sc_core::sc_time_stamp();               \
    SC_REPORT_ERROR(name(), __oss.str().c_str());                              \
  } while (0)
// ============================================================

template <typename T>
class DMA_Controller : public sc_core::sc_module {
public:
  // ===== Ports =====
  sc_core::sc_in<bool> clk;

  // 控制訊號
  sc_core::sc_in<bool> dma_start; // 拉高表示開始搬運
  sc_core::sc_out<bool> dma_busy; // 正在搬運
  sc_core::sc_out<bool> dma_done; // 搬運完成（脈衝一拍）

  // 選擇來源/目的哪一個 buffer（0..N-1）
  // 建議：0..(bufs_.size()-1) 為 buffer，31=MEM
  sc_core::sc_in<sc_dt::sc_uint<5>> src_sel; // 0..(N-1) or 31
  sc_core::sc_in<sc_dt::sc_uint<5>> dst_sel; // 0..(N-1) or 31

  // 起始 index 與長度
  // * 端點是 MEM：src_row/dst_row 表示 DRAM 的起始列（row）；每列 DRAM_COLS
  //   個元素
  // * 端點是 BUF：src_idx/dst_idx 表示 buffer 的「元素起始索引」（非 row）
  sc_core::sc_in<int>
      src_idx; // 當 src 是 BUF 時的元素起始索引；當 src 是 MEM 時視為 src_row
  sc_core::sc_in<int>
      dst_idx; // 當 dst 是 BUF 時的元素起始索引；當 dst 是 MEM 時視為 dst_row
  sc_core::sc_in<int> length; // MEM<->BUF: rows；BUF->BUF: N elements

  // ====== Memory (row-range) FIFOs ======
  sc_core::sc_fifo_out<MemRowReadReq<T>> mem_rd_req_rows;  // Hub/DRAM ← req
  sc_core::sc_fifo_in<T> mem_rd_data;                      // Hub/DRAM → data
  sc_core::sc_fifo_out<MemRowWriteReq<T>> mem_wr_req_rows; // Hub/DRAM ← req
  sc_core::sc_fifo_out<T> mem_wr_data;                     // Hub/DRAM ← data
  sc_core::sc_fifo_in<bool> mem_wr_done;                   // Hub/DRAM → ack

  SC_HAS_PROCESS(DMA_Controller);

  // ========== 建構子 (C): 通用（任意多組） ==========
  //
  // buffers        : 給 DMA 讀用的「真實 sc_signal buffer」
  // shadow_buffers : 給 DMA 寫用的「shadow array」，之後由 Tcore 仲裁寫回
  // sc_signal
  //
  DMA_Controller(
      sc_core::sc_module_name name,
      const std::vector<sc_core::sc_vector<sc_core::sc_signal<T>> *> &buffers,
      const std::vector<std::vector<T> *> &shadow_buffers,
      int rbw = 8, int wbw = 8, int overhead = 5, int dram_cols = 64);

  // Main thread function
  void run();

private:
  static constexpr int SEL_MEM = CBI::DMA::SEL_MEM;

  // Runtime parameters
  int rbw_;
  int wbw_;
  int overhead_;
  int dram_cols_;

  // 可變長度：指向多組 buffer 的指標（每組為一條 sc_vector<sc_signal<T>>）
  // 注意：順序定義了 src_sel/dst_sel 的語意！
  std::vector<sc_core::sc_vector<sc_core::sc_signal<T>> *> bufs_;

  // ★ 新增：對應每一個 buffer 的「shadow 寫入緩衝區」
  //   - DMA 只會寫這裡
  //   - 實際的 sc_signal 寫入由 Tcore 仲裁後統一寫入
  std::vector<std::vector<T> *> shadow_bufs_;
};

#endif // DMA_CONTROLLER_H