#include "Sim.h"

// ===========================================================================
// Simulator Constructor
// ===========================================================================
template <typename T>
Simulator<T>::Simulator(
    sc_core::sc_module_name name,
    std::size_t dram_rows, int dram_cols,
    int nx, int ny, int lanes,
    const std::string &dram_path_base)
    : sc_core::sc_module(name), dram_rows_(dram_rows), dram_cols_(dram_cols),
      nx_(nx), ny_(ny), lanes_(lanes), num_nodes_(nx * ny), ncores_(nx * ny),
      clk("clk"), all_done("all_done"),
      tcore_done_sig("tcore_done_sig", ncores_) {

  // Runtime check instead of static_assert
  if (dram_cols_ != 64) {
    SC_REPORT_ERROR(name(), "Array/DRAM bus width must be 64.");
    return;
  }

  // Resize all dynamic vectors
  tcore.resize(num_nodes_, nullptr);
  dram.resize(num_nodes_, nullptr);
  dram_rd_req.resize(num_nodes_, nullptr);
  dram_rd_data.resize(num_nodes_, nullptr);
  dram_wr_req.resize(num_nodes_, nullptr);
  dram_wr_data.resize(num_nodes_, nullptr);
  dram_wr_done.resize(num_nodes_, nullptr);
  dram_rd_busy_sig.resize(ncores_);
  dram_wr_busy_sig.resize(ncores_);
  noc_cmd_to_noc.resize(num_nodes_, nullptr);
  noc_data_to_noc.resize(num_nodes_, nullptr);
  noc_cmd_from_noc.resize(num_nodes_, nullptr);
  noc_data_from_noc.resize(num_nodes_, nullptr);
  tcore_vector_busy_sig.resize(ncores_);
  tcore_array_busy_sig.resize(ncores_);
  tcore_dma_busy_sig.resize(ncores_);
  tcore_Router_send_busy_sig.resize(ncores_);
  tcore_Router_recv_busy_sig.resize(ncores_);

  // =====================================================================
  // 先建立 DRAM ↔ Tcore 之間的 FIFO（用指定深度）
  // 再建立 NoC ↔ Tcore 的 FIFO
  // =====================================================================
  for (int id = 0; id < num_nodes_; ++id) {
    // DRAM FIFOs
    dram_rd_req[id] =
        new sc_core::sc_fifo<MemRowReadReq<T>>(FIFO_RD_REQ_DEPTH);
    dram_rd_data[id] = new sc_core::sc_fifo<T>(FIFO_RD_DATA_DEPTH);

    dram_wr_req[id] =
        new sc_core::sc_fifo<MemRowWriteReq<T>>(FIFO_WR_REQ_DEPTH);
    dram_wr_data[id] = new sc_core::sc_fifo<T>(FIFO_WR_DATA_DEPTH);
    dram_wr_done[id] = new sc_core::sc_fifo<bool>(FIFO_WR_DONE_DEPTH);

    // NoC FIFOs
    noc_cmd_to_noc[id] =
        new sc_core::sc_fifo<NocCmd<T>>(FIFO_NOC_CMD_TO_NOC_DEPTH);
    noc_data_to_noc[id] = new sc_core::sc_fifo<T>(FIFO_NOC_DATA_TO_NOC_DEPTH);

    noc_cmd_from_noc[id] =
        new sc_core::sc_fifo<NocCmd<T>>(FIFO_NOC_CMD_FROM_NOC_DEPTH);
    noc_data_from_noc[id] =
        new sc_core::sc_fifo<T>(FIFO_NOC_DATA_FROM_NOC_DEPTH);
  }

  // =====================================================================
  // 建立 NoC
  // =====================================================================
  noc = new NoC<T>("NoC", lanes_, nx_, ny_);
  noc->clk(clk);
  noc->noc_busy(noc_busy_sig); // 只綁一次

  // =====================================================================
  // 建立 nx_ × ny_ 顆 Tcore + DRAM，
  // 並把「相同 id」的 Tcore 與 DRAM 綁在一起
  // 同時將每個 node 也接到 NoC 上。
  //
  // node_id = y * nx_ + x
  // =====================================================================
  for (int y = 0; y < ny_; ++y) {
    for (int x = 0; x < nx_; ++x) {
      const int id = y * nx_ + x;

      // ---------------------------
      // 1) 產生這顆 DRAM 的檔名
      //    若 base 是 ".../DRAM.csv"，會變成 ".../DRAM_Tcore0.csv"
      // ---------------------------
      std::string prefix = dram_path_base;
      std::string ext;
      {
        std::size_t slash_pos = prefix.find_last_of("/\\");
        std::size_t dot_pos = prefix.find_last_of('.');
        if (dot_pos != std::string::npos &&
            (slash_pos == std::string::npos || dot_pos > slash_pos) &&
            prefix.substr(dot_pos) == ".csv") {
          ext = prefix.substr(dot_pos);       // ".csv"
          prefix = prefix.substr(0, dot_pos); // 去掉副檔名
        }
      }
      std::string dram_path = prefix + "_Tcore" + std::to_string(id) + ext;

      // ---------------------------
      // 2) 建立 DRAM(id)
      // ---------------------------
      std::string dram_name = "DRAM_" + std::to_string(id);
      dram[id] =
          new DRAM<T>(dram_name.c_str(), dram_path, dram_rows_, dram_cols_);

      dram[id]->clk(clk);
      dram[id]->dram_rd_busy(dram_rd_busy_sig[id]);
      dram[id]->dram_wr_busy(dram_wr_busy_sig[id]);

      // 注意：這裡要解參考 pointer（*dram_rd_req[id]）
      dram[id]->rd_req_rows(*dram_rd_req[id]);
      dram[id]->rd_data(*dram_rd_data[id]);
      dram[id]->wr_req_rows(*dram_wr_req[id]);
      dram[id]->wr_data(*dram_wr_data[id]);
      dram[id]->wr_done(*dram_wr_done[id]);

      // ---------------------------
      // 3) 建立 Tcore(id, 對應座標 x,y)
      //    ISA 檔：/home/wilson/SystemC/ISA/Tcore{id}.csv
      // ---------------------------
      std::string isa_path = "/home/wilson/SystemC/llama32_ISA/Tcore" +
                             std::to_string(id) + ".csv";
      std::string tcore_name = "Tcore_" + std::to_string(id);

      tcore[id] = new Tcore<T>(tcore_name.c_str(), x, y,
                               dram_rows_, dram_cols_, isa_path);

      tcore[id]->clk(clk);

      // ---------------------------
      // 4) 直接把這顆 Tcore 接到「自己的 DRAM」
      //    不經過 MemHub，每對 (Tcore, DRAM) 自成一組
      // ---------------------------
      tcore[id]->Tcore_rd_req(*dram_rd_req[id]);
      tcore[id]->Tcore_rd_data(*dram_rd_data[id]);

      tcore[id]->Tcore_wr_req(*dram_wr_req[id]);
      tcore[id]->Tcore_wr_data(*dram_wr_data[id]);
      tcore[id]->Tcore_wr_done(*dram_wr_done[id]);

      // ---------------------------
      // 5) Tcore ↔ NoC 的 FIFO 連線
      //    id = y * nx_ + x 對應 NoC 的 node
      // ---------------------------

      // command 路徑：
      //   Tcore.noc_cmd_out → NoC.noc_cmd_in[id]
      //   NoC.noc_cmd_out[id] → Tcore.noc_cmd_in
      tcore[id]->noc_cmd_out(*noc_cmd_to_noc[id]);
      tcore[id]->noc_cmd_in(*noc_cmd_from_noc[id]);

      noc->noc_cmd_in[id](*noc_cmd_to_noc[id]);
      noc->noc_cmd_out[id](*noc_cmd_from_noc[id]);

      // data 路徑：
      //   Tcore.noc_data_out → NoC.noc_data_in[id]
      //   NoC.noc_data_out[id] → Tcore.noc_data_in
      tcore[id]->noc_data_out(*noc_data_to_noc[id]);
      tcore[id]->noc_data_in(*noc_data_from_noc[id]);

      noc->noc_data_in[id](*noc_data_to_noc[id]);
      noc->noc_data_out[id](*noc_data_from_noc[id]);

      // ---------------------------
      // 6) all_done + busy monitor (只綁這一組 signal)
      // ---------------------------
      tcore[id]->all_done(tcore_done_sig[id]);
      tcore[id]->mon_vector_busy(tcore_vector_busy_sig[id]);
      tcore[id]->mon_array_busy(tcore_array_busy_sig[id]);
      tcore[id]->mon_dma_busy(tcore_dma_busy_sig[id]);
      tcore[id]->mon_Router_send_busy(tcore_Router_send_busy_sig[id]);
      tcore[id]->mon_Router_recv_busy(tcore_Router_recv_busy_sig[id]);
    }
  }

  // =====================================================================
  // 把所有 tcore_done_sig AND 起來，輸出到 Simulator 的 all_done port
  // =====================================================================
  SC_METHOD(combine_all_done);
  for (int i = 0; i < ncores_; ++i) {
    sensitive << tcore_done_sig[i];
  }
  dont_initialize();
}

// ===========================================================================
// Simulator Destructor
// ===========================================================================
template <typename T>
Simulator<T>::~Simulator() {
  for (int i = 0; i < num_nodes_; ++i) {
    delete tcore[i];
    delete dram[i];

    // 把我們 new 出來的 FIFO 一起刪掉（DRAM ↔ Tcore）
    delete dram_rd_req[i];
    delete dram_rd_data[i];
    delete dram_wr_req[i];
    delete dram_wr_data[i];
    delete dram_wr_done[i];

    // NoC ↔ Tcore
    delete noc_cmd_to_noc[i];
    delete noc_data_to_noc[i];
    delete noc_cmd_from_noc[i];
    delete noc_data_from_noc[i];
  }
  delete noc;
}

// ===========================================================================
// combine_all_done: 將所有 Tcore 的 all_done AND 起來
// ===========================================================================
template <typename T>
void Simulator<T>::combine_all_done() {
  bool ok = true;
  for (int i = 0; i < ncores_; ++i) {
    if (!tcore_done_sig[i].read()) {
      ok = false;
      break;
    }
  }
  all_done.write(ok);
}

// ===========================================================================
// Explicit template instantiation
// ===========================================================================
template class Simulator<sc_dt::sc_int<16>>;
