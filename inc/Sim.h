#ifndef CBI_SIMULATOR_H
#define CBI_SIMULATOR_H

#include <string>
#include <systemc.h>

#include "DRAM.h"
#include "NoC.h"
#include "Params.h"
#include "TCore.h"
#include "utils.h"

template <typename T>
class Simulator : public sc_core::sc_module {
public:
  // ===== Runtime Parameters =====
  const std::size_t dram_rows_;
  const int dram_cols_;
  const int nx_;
  const int ny_;
  const int lanes_;
  const int num_nodes_;
  const int ncores_;

  // ===== FIFO 深度參數（使用 Params.h）=====
  // DRAM ↔ Tcore
  static constexpr int FIFO_RD_REQ_DEPTH = CBI::Simulator::FIFO_RD_REQ_DEPTH;
  static constexpr int FIFO_RD_DATA_DEPTH = CBI::Simulator::FIFO_RD_DATA_DEPTH;
  static constexpr int FIFO_WR_REQ_DEPTH = CBI::Simulator::FIFO_WR_REQ_DEPTH;
  static constexpr int FIFO_WR_DATA_DEPTH = CBI::Simulator::FIFO_WR_DATA_DEPTH;
  static constexpr int FIFO_WR_DONE_DEPTH = CBI::Simulator::FIFO_WR_DONE_DEPTH;

  // NoC ↔ Tcore
  static constexpr int FIFO_NOC_CMD_TO_NOC_DEPTH = CBI::Simulator::FIFO_NOC_CMD_TO_NOC_DEPTH;
  static constexpr int FIFO_NOC_DATA_TO_NOC_DEPTH = CBI::Simulator::FIFO_NOC_DATA_TO_NOC_DEPTH;
  static constexpr int FIFO_NOC_CMD_FROM_NOC_DEPTH = CBI::Simulator::FIFO_NOC_CMD_FROM_NOC_DEPTH;
  static constexpr int FIFO_NOC_DATA_FROM_NOC_DEPTH = CBI::Simulator::FIFO_NOC_DATA_FROM_NOC_DEPTH;

  // ===== 對外 Ports =====
  sc_core::sc_in<bool> clk;       // 外部 clock
  sc_core::sc_out<bool> all_done; // 所有 Tcore 都完成 → true

  sc_vector<sc_signal<bool>> tcore_done_sig;

  // ===== 子模組 =====
  // 一個 NoC + num_nodes_ 顆 Tcore + num_nodes_ 顆 DRAM
  NoC<T> *noc{nullptr};
  std::vector<Tcore<T>*> tcore;
  std::vector<DRAM<T>*> dram;

  // ===== 每顆 Tcore 專屬的 DRAM FIFO =====
  // 改成 pointer array，讓我們可以在建構子裡用 new 指定深度
  std::vector<sc_core::sc_fifo<MemRowReadReq<T>>*> dram_rd_req;
  std::vector<sc_core::sc_fifo<T>*> dram_rd_data;

  std::vector<sc_core::sc_fifo<MemRowWriteReq<T>>*> dram_wr_req;
  std::vector<sc_core::sc_fifo<T>*> dram_wr_data;
  std::vector<sc_core::sc_fifo<bool>*> dram_wr_done;

  // DRAM busy signals（每顆一組，方便 BusyMeter / trace）
  std::vector<sc_core::sc_signal<bool>> dram_rd_busy_sig;
  std::vector<sc_core::sc_signal<bool>> dram_wr_busy_sig;

  // ===== NoC FIFO（Tcore ↔ NoC）=====
  // 也改成 pointer array，可用參數調整深度
  // Tcore → NoC：command & data
  std::vector<sc_core::sc_fifo<NocCmd<T>>*> noc_cmd_to_noc;
  std::vector<sc_core::sc_fifo<T>*> noc_data_to_noc;

  // NoC → Tcore：command & data
  std::vector<sc_core::sc_fifo<NocCmd<T>>*> noc_cmd_from_noc;
  std::vector<sc_core::sc_fifo<T>*> noc_data_from_noc;

  // ===== 監視用：每顆 Tcore 的 all_done & busy =====
  // sc_core::sc_signal<bool> tcore_done_sig[ncores_]; // Tcore.all_done
  std::vector<sc_core::sc_signal<bool>>
      tcore_vector_busy_sig; // Tcore.mon_vector_busy
  std::vector<sc_core::sc_signal<bool>> tcore_array_busy_sig; // Tcore.mon_array_busy
  std::vector<sc_core::sc_signal<bool>> tcore_dma_busy_sig;   // Tcore.mon_dma_busy
  // sc_core::sc_signal<bool>
  //     tcore_Router_busy_sig[ncores_]; // Tcore.mon_Router_busy
  std::vector<sc_core::sc_signal<bool>>
      tcore_Router_send_busy_sig; // Tcore.mon_Router_busy
  std::vector<sc_core::sc_signal<bool>>
      tcore_Router_recv_busy_sig; // Tcore.mon_Router_busy

  // NoC busy（你在 NoC.h 裡要有：sc_out<bool> noc_busy;）
  sc_core::sc_signal<bool> noc_busy_sig;

  SC_HAS_PROCESS(Simulator);

  // dram_path_base：例如 "/home/wilson/SystemC/DRAM_txt/DRAM.csv"
  // 內部會變成 DRAM_Tcore0.csv, DRAM_Tcore1.csv, ...
  Simulator(sc_core::sc_module_name name,
            std::size_t dram_rows, int dram_cols,
            int nx = 2, int ny = 2, int lanes = 8,
            const std::string &dram_path_base =
                "/home/wilson/SystemC/DRAM_txt/DRAM.csv");

  ~Simulator() override;

private:
  // 將所有 Tcore 的 all_done AND 起來
  void combine_all_done();
};

#endif // SIMULATOR_H