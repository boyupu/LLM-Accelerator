#include "TCore.h"

// ===========================================================================
// Tcore Constructor
// ===========================================================================
template <typename T>
Tcore<T>::Tcore(
    sc_core::sc_module_name name, int x, int y, int dram_rows, int dram_cols,
    const std::string &csv_path)
    : sc_core::sc_module(name), dram_rows_(dram_rows), dram_cols_(dram_cols),
      clk("clk"), Tcore_rd_req("Tcore_rd_req"),
      Tcore_rd_data("Tcore_rd_data"), Tcore_wr_req("Tcore_wr_req"),
      Tcore_wr_data("Tcore_wr_data"), Tcore_wr_done("Tcore_wr_done"),
      all_done("all_done"), noc_cmd_in("noc_cmd_in"),
      noc_cmd_out("noc_cmd_out"), noc_data_in("noc_data_in"),
      noc_data_out("noc_data_out") {

  // ---------- 建立 12 組 buffers ----------
  const std::array<int, NUM_BUFS> SIZES = {
      2048, 2048, 2048, 2048, 2048, // 0..4
      512,  512,                    // 5..6
      2048, 2048, 2048, 2048, 2048  // 7..11
  };

  // 1) 先建立真正的 sc_signal buffers
  for (std::size_t i = 0; i < SIZES.size(); ++i) {
    std::string nm = std::string("BUF") + std::to_string(i);
    bufs[i] = std::make_unique<sc_core::sc_vector<sc_core::sc_signal<T>>>(
        nm.c_str(), SIZES[i]);
  }

  // 2) 再建立 shadow buffers（跟 SIZES 對齊）
  shadow_dma_buf.resize(SIZES.size());
  shadow_router_buf.resize(SIZES.size());
  for (std::size_t i = 0; i < SIZES.size(); ++i) {
    shadow_dma_buf[i].assign(SIZES[i], T(0));
    shadow_router_buf[i].assign(SIZES[i], T(0));
  }

  // ---------- 建立 Router，並將 Tcore 的 bufs[] / shadow 指給它 ----------
  tcore_x.write(sc_dt::sc_uint<5>(x));
  tcore_y.write(sc_dt::sc_uint<5>(y));

  router = new Router<T>("Router", dram_cols_);
  router->clk(clk);

  for (std::size_t i = 0; i < SIZES.size(); ++i) {
    router->bufs[i] = bufs[i].get();                // 給 Router 讀用
    router->shadow_bufs[i] = &shadow_router_buf[i]; // 給 Router 寫用
  }

  router->Router_cmd_in(noc_cmd_in);
  router->Router_cmd_out(noc_cmd_out);
  router->Router_data_in(noc_data_in);
  router->Router_data_out(noc_data_out);

  router->start(sig_Router_start);
  router->is_send(sig_Router_is_send);
  router->src_buf(sig_Router_src_buf);
  router->dst_buf(sig_Router_dst_buf);
  router->src_idx(sig_Router_src_idx);
  router->dst_idx(sig_Router_dst_idx);
  router->length(sig_Router_length);
  router->src_x(tcore_x);
  router->src_y(tcore_y);
  router->dst_x(sig_Router_dst_x);
  router->dst_y(sig_Router_dst_y);

  // ===== Multicast ports (Controller -> Router) =====
  router->is_mcast(sig_Router_is_mcast);
  router->mcast_num(sig_Router_mcast_num);

  for (int i = 0; i < MAX_MCAST_DESTS; ++i) {
    router->mcast_dst_x[i](sig_Router_mcast_dst_x[i]);
    router->mcast_dst_y[i](sig_Router_mcast_dst_y[i]);
    router->mcast_dst_buf[i](sig_Router_mcast_dst_buf[i]);
    router->mcast_dst_idx[i](sig_Router_mcast_dst_idx[i]);
  }

  // 新版：四個 busy/done
  router->Router_send_busy(sig_Router_send_busy);
  router->Router_send_done(sig_Router_send_done);
  router->Router_recv_busy(sig_Router_recv_busy);
  router->Router_recv_done(sig_Router_recv_done);

  // 新版：RECV 目的 buffer 回報 + grant
  router->recv_dst_buf(sig_Router_recv_dst_buf);
  router->recv_dst_buf_valid(sig_Router_recv_dst_valid);
  router->recv_buf_grant(sig_Router_recv_buf_grant);

  // 基本 Router 控制訊號初值（注意：grant 由 Controller 單獨 drive）
  sig_Router_start.write(false);
  sig_Router_is_send.write(false);
  sig_Router_src_buf.write(0);
  sig_Router_dst_buf.write(0);
  sig_Router_src_idx.write(0);
  sig_Router_dst_idx.write(0);
  sig_Router_length.write(0);
  sig_Router_dst_x.write(0);
  sig_Router_dst_y.write(0);

  // Multicast init
  sig_Router_is_mcast.write(false);
  sig_Router_mcast_num.write(0);
  for (int i = 0; i < MAX_MCAST_DESTS; ++i) {
    sig_Router_mcast_dst_x[i].write(0);
    sig_Router_mcast_dst_y[i].write(0);
    sig_Router_mcast_dst_buf[i].write(0);
    sig_Router_mcast_dst_idx[i].write(0);
  }

  sig_Router_send_busy.write(false);
  sig_Router_send_done.write(false);
  sig_Router_recv_busy.write(false);
  sig_Router_recv_done.write(false);
  sig_Router_recv_dst_buf.write(0);
  sig_Router_recv_dst_valid.write(false);
  // sig_Router_recv_buf_grant 由 Core_Controller 負責

  // ---------- 建立 Array ----------
  array = new Array<T>("Array", dram_rows_, dram_cols_);
  array->clk(clk);

  for (std::size_t k = 0; k < 2048; ++k) {
    array->Array_input_buffer[k]((*bufs[BUF_ARRAY_IN])[k]);
    array->Array_output_buffer[k]((*bufs[BUF_ARRAY_OUT])[k]);
  }

  for (std::size_t k = 0; k < 2048; ++k) {
    array->Array_K_buffer[k]((*bufs[BUF_K])[k]);
    array->Array_V_buffer[k]((*bufs[BUF_V])[k]);
  }

  sig_seq_len.write(17);
  array->seq_len(sig_seq_len);
  array->head_num(sig_array_head_num);

  array->Array_mem_rd_req_rows(fifo_array_rd_req);
  array->Array_mem_rd_data(fifo_array_rd_data);

  // ---------- 建立 Vector(2048) ----------
  vector_unit = new Vector<T>("Vector", 2048);
  vector_unit->clk(clk);
  vector_unit->Vector_step(sig_vector_step);
  sig_vector_step.write(0);

  for (std::size_t j = 0; j < 2048; ++j) {
    vector_unit->input_buffer[j]((*bufs[BUF_VEC_IN])[j]);
    vector_unit->weight_buffer[j]((*bufs[BUF_VEC_W])[j]);
    vector_unit->output_buffer[j]((*bufs[BUF_VEC_OUT])[j]);
  }

  // ---------- 準備 DMA 用的 buffer / shadow 列表 ----------
  std::vector<sc_core::sc_vector<sc_core::sc_signal<T>> *> dma_bufs;
  std::vector<std::vector<T> *> dma_shadow_ptrs;
  dma_bufs.reserve(SIZES.size());
  dma_shadow_ptrs.reserve(SIZES.size());
  for (std::size_t i = 0; i < SIZES.size(); ++i) {
    dma_bufs.push_back(bufs[i].get());
    dma_shadow_ptrs.push_back(&shadow_dma_buf[i]);
  }

  // ---------- 建立 3 個 DMA ----------
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    std::ostringstream nm;
    nm << "dma" << ch;
    dma[ch] = new DMA_Controller<T>(nm.str().c_str(),
                                    dma_bufs, dma_shadow_ptrs,
                                    8, 8, 5, dram_cols_);
    dma[ch]->clk(clk);

    dma[ch]->mem_rd_req_rows(fifo_dma_rd_req[ch]);
    dma[ch]->mem_rd_data(fifo_dma_rd_data[ch]);
    dma[ch]->mem_wr_req_rows(fifo_dma_wr_req[ch]);
    dma[ch]->mem_wr_data(fifo_dma_wr_data[ch]);
    dma[ch]->mem_wr_done(fifo_dma_wr_done[ch]);
  }

  // ---------- 建立 Core_Controller ----------
  controller = new Core_Controller("Core_Controller", csv_path);
  controller->clk(clk);

  // Controller ↔ Vector
  controller->vector_start(sig_vector_start);
  controller->vector_mode(sig_vector_mode);
  controller->vector_DIM(sig_vector_DIM);
  controller->Vector_busy(sig_vector_busy);
  controller->Vector_done(sig_vector_done);

  vector_unit->vector_start(sig_vector_start);
  vector_unit->vector_mode(sig_vector_mode);
  vector_unit->DIM(sig_vector_DIM);
  vector_unit->Vector_busy(sig_vector_busy);
  vector_unit->Vector_done(sig_vector_done);

  // Controller ↔ Array
  controller->Array_start(sig_array_start);
  controller->Array_mode(sig_array_mode);
  controller->Array_DIM(sig_array_DIM);
  controller->Array_REPEAT(sig_array_REPEAT);
  controller->Array_WEIGHT_ADDR(sig_array_WEIGHT_ADDR);
  controller->Array_FIR_ADDR(sig_array_FIR_ADDR);
  controller->Array_SEC_ADDR(sig_array_SEC_ADDR);
  controller->Array_head_num(sig_array_head_num);
  controller->Array_busy(sig_array_busy);
  controller->Array_done(sig_array_done);

  array->Array_start(sig_array_start);
  array->Array_mode(sig_array_mode);
  array->DIM(sig_array_DIM);
  array->REPEAT(sig_array_REPEAT);
  array->WEIGHT_ADDR(sig_array_WEIGHT_ADDR);
  array->FIR_ADDR(sig_array_FIR_ADDR);
  array->SEC_ADDR(sig_array_SEC_ADDR);
  array->Array_busy(sig_array_busy);
  array->Array_done(sig_array_done);

  // Controller ↔ DMA（多通道連線）
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    controller->dma_start[ch](sig_dma_start[ch]);
    controller->dma_busy[ch](sig_dma_busy[ch]);
    controller->dma_done[ch](sig_dma_done[ch]);
    controller->dma_src_sel[ch](sig_dma_src_sel[ch]);
    controller->dma_dst_sel[ch](sig_dma_dst_sel[ch]);
    controller->dma_src_idx[ch](sig_dma_src_idx[ch]);
    controller->dma_dst_idx[ch](sig_dma_dst_idx[ch]);
    controller->dma_length[ch](sig_dma_length[ch]);

    dma[ch]->dma_start(sig_dma_start[ch]);
    dma[ch]->dma_busy(sig_dma_busy[ch]);
    dma[ch]->dma_done(sig_dma_done[ch]);
    dma[ch]->src_sel(sig_dma_src_sel[ch]);
    dma[ch]->dst_sel(sig_dma_dst_sel[ch]);
    dma[ch]->src_idx(sig_dma_src_idx[ch]);
    dma[ch]->dst_idx(sig_dma_dst_idx[ch]);
    dma[ch]->length(sig_dma_length[ch]);
  }

  // Controller ↔ Router：基本控制 + busy/done
  controller->Router_start(sig_Router_start);
  controller->Router_is_send(sig_Router_is_send);
  controller->Router_src_buf(sig_Router_src_buf);
  controller->Router_dst_buf(sig_Router_dst_buf);
  controller->Router_src_idx(sig_Router_src_idx);
  controller->Router_dst_idx(sig_Router_dst_idx);
  controller->Router_length(sig_Router_length);
  controller->Router_dst_x(sig_Router_dst_x);
  controller->Router_dst_y(sig_Router_dst_y);
  // ===== Multicast ports (Controller -> Router) =====
  controller->Router_is_mcast(sig_Router_is_mcast);
  controller->Router_mcast_num(sig_Router_mcast_num);

  for (int i = 0; i < MAX_MCAST_DESTS; ++i) {
    controller->Router_mcast_dst_x[i](sig_Router_mcast_dst_x[i]);
    controller->Router_mcast_dst_y[i](sig_Router_mcast_dst_y[i]);
    controller->Router_mcast_dst_buf[i](sig_Router_mcast_dst_buf[i]);
    controller->Router_mcast_dst_idx[i](sig_Router_mcast_dst_idx[i]);
  }

  controller->Router_send_busy(sig_Router_send_busy);
  controller->Router_send_done(sig_Router_send_done);
  controller->Router_recv_busy(sig_Router_recv_busy);
  controller->Router_recv_done(sig_Router_recv_done);

  // Controller ↔ Router：RECV dst_buf / valid / grant
  controller->Router_recv_dst_buf(sig_Router_recv_dst_buf);
  controller->Router_recv_dst_valid(sig_Router_recv_dst_valid);
  controller->Router_recv_buf_grant(sig_Router_recv_buf_grant);

  controller->all_done(all_done);

  // ---------- 仲裁 SC_METHOD ----------
  SC_METHOD(route_rd_req);
  sensitive << clk.pos();
  sensitive << fifo_array_rd_req.data_written_event();
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    sensitive << fifo_dma_rd_req[ch].data_written_event();
  }
  dont_initialize();

  SC_METHOD(route_rd_data);
  sensitive << clk.pos();
  // sensitive << Tcore_rd_data.data_written_event();
  dont_initialize();

  SC_METHOD(relay_monitors);
  sensitive << sig_vector_busy << sig_array_busy;
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    sensitive << sig_dma_busy[ch];
  }
  sensitive << sig_Router_send_busy << sig_Router_recv_busy;
  dont_initialize();

  // ★ 由 Tcore 統一把 shadow commit 到真實 bufs
  SC_METHOD(update_real_bufs);
  sensitive << sig_Router_recv_done;
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    sensitive << sig_dma_done[ch];
  }
  dont_initialize();

  // ========== DMA write path 仲裁 ==========
  SC_METHOD(route_wr_req);
  sensitive << clk.pos();
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    sensitive << fifo_dma_wr_req[ch].data_written_event();
  }
  dont_initialize();

  SC_METHOD(route_wr_data);
  sensitive << clk.pos();
  // 可以只用 clock 輪詢，不加 data_written_event 也可以
  dont_initialize();

  SC_METHOD(route_wr_done);
  sensitive << clk.pos();
  // 同樣用 clock 輪詢 Tcore_wr_done
  dont_initialize();
}

// ===========================================================================
// route_rd_req: 讀請求 MUX
// ===========================================================================
template <typename T>
void Tcore<T>::route_rd_req() {
  while (true) {
    const int avail_arr = fifo_array_rd_req.num_available();
    int avail_dma[NUM_DMA_CH];
    for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
      avail_dma[ch] = fifo_dma_rd_req[ch].num_available();
    }

    // 都沒有 request 就結束
    bool any_req = (avail_arr > 0);
    for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
      any_req = any_req || (avail_dma[ch] > 0);
    }
    if (!any_req)
      break;

    if (Tcore_rd_req.num_free() <= 0)
      break;

    const char *who = nullptr;
    sc_core::sc_fifo<MemRowReadReq<T>> *src_fifo = nullptr;
    int src_dma_ch = -1;

    if (avail_arr > 0) {
      who = "ARRAY";
      src_fifo = &fifo_array_rd_req;

      // 檢查是否同時有 DMA request（理論上不應該）
      int dma_cnt = 0;
      for (int ch = 0; ch < NUM_DMA_CH; ++ch)
        if (avail_dma[ch] > 0)
          ++dma_cnt;
      if (dma_cnt > 0) {
        SC_REPORT_ERROR(this->name(),
                        "route_rd_req: ARRAY and DMA both have DRAM read reqs "
                        "(check Core_Controller DRAM gating)");
      }
    } else {
      // 從 DMA 中選一個（理論上只能有 1 個 channel 有 request）
      for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
        if (avail_dma[ch] > 0) {
          if (src_fifo == nullptr) {
            who = "DMA";
            src_fifo = &fifo_dma_rd_req[ch];
            src_dma_ch = ch;
          } else {
            SC_REPORT_ERROR(
                this->name(),
                "route_rd_req: multiple DMA channels have DRAM read reqs "
                "(check Core_Controller DRAM gating)");
          }
        }
      }
    }

    if (!src_fifo)
      break;

    MemRowReadReq<T> r;
    if (!src_fifo->nb_read(r)) {
      SC_REPORT_ERROR(this->name(),
                      "route_rd_req: src_fifo num_available>0 but nb_read "
                      "failed");
      break;
    }

    std::ostringstream oss;
    oss << "[arbiter] pick " << who << " rd_req {row=" << r.row
        << ", rows=" << r.rows << "}" << " | t=" << sc_time_stamp();
    if (src_dma_ch >= 0)
      oss << " (dma_ch=" << src_dma_ch << ")";
    SC_REPORT_INFO(this->name(), oss.str().c_str());

    if (!Tcore_rd_req.nb_write(r)) {
      SC_REPORT_ERROR(this->name(),
                      "route_rd_req: Tcore_rd_req unexpectedly full");
      break;
    }

    // 記錄這一段 DRAM request 是誰的
    if (avail_arr > 0) {
      dram_owner_ = -2; // ARRAY
    } else {
      dram_owner_ = src_dma_ch; // DMA ch
    }
  }
}

// ===========================================================================
// route_rd_data: 讀資料 DEMUX
// ===========================================================================
template <typename T>
void Tcore<T>::route_rd_data() {
  while (true) {
    if (Tcore_rd_data.num_available() <= 0)
      break;

    sc_core::sc_fifo<T> *tgt_fifo = nullptr;

    if (dram_owner_ == -2) {
      tgt_fifo = &fifo_array_rd_data;
    } else if (dram_owner_ >= 0 && dram_owner_ < NUM_DMA_CH) {
      tgt_fifo = &fifo_dma_rd_data[dram_owner_];
    } else {
      SC_REPORT_ERROR(this->name(),
                      "route_rd_data: DRAM data available but dram_owner_ "
                      "is NONE");
      break;
    }

    if (tgt_fifo->num_free() <= 0) {
      SC_REPORT_ERROR(this->name(),
                      "route_rd_data: target FIFO full; will retry later");
      break;
    }

    T d;
    if (!Tcore_rd_data.nb_read(d)) {
      SC_REPORT_ERROR(this->name(),
                      "route_rd_data: upstream became empty unexpectedly");
      break;
    }

    if (!tgt_fifo->nb_write(d)) {
      SC_REPORT_ERROR(this->name(),
                      "route_rd_data: target FIFO unexpectedly full after check");
      break;
    }
  }
}

// ===========================================================================
// relay_monitors: 監控信號中繼
// ===========================================================================
template <typename T>
void Tcore<T>::relay_monitors() {
  mon_vector_busy.write(sig_vector_busy.read());
  mon_array_busy.write(sig_array_busy.read());

  bool dma_or = false;
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    dma_or = dma_or || sig_dma_busy[ch].read();
  }
  mon_dma_busy.write(dma_or);

  mon_Router_send_busy.write(sig_Router_send_busy.read());
  mon_Router_recv_busy.write(sig_Router_recv_busy.read());
}

// ===========================================================================
// route_wr_req: 寫請求 MUX
// ===========================================================================
template <typename T>
void Tcore<T>::route_wr_req() {
  while (true) {
    int avail_dma[NUM_DMA_CH];
    bool any_req = false;
    for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
      avail_dma[ch] = fifo_dma_wr_req[ch].num_available();
      any_req = any_req || (avail_dma[ch] > 0);
    }

    if (!any_req)
      break;

    if (Tcore_wr_req.num_free() <= 0)
      break;

    sc_core::sc_fifo<MemRowWriteReq<T>> *src_fifo = nullptr;
    int src_ch = -1;

    for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
      if (avail_dma[ch] > 0) {
        if (!src_fifo) {
          src_fifo = &fifo_dma_wr_req[ch];
          src_ch = ch;
        } else {
          SC_REPORT_ERROR(this->name(),
                          "route_wr_req: multiple DMA channels have DRAM write reqs "
                          "(check Core_Controller DRAM gating)");
        }
      }
    }

    if (!src_fifo)
      break;

    MemRowWriteReq<T> w;
    if (!src_fifo->nb_read(w)) {
      SC_REPORT_ERROR(this->name(),
                      "route_wr_req: src_fifo num_available>0 but nb_read "
                      "failed");
      break;
    }

    std::ostringstream oss;
    oss << "wr_arbiter: pick DMA ch=" << src_ch << " wr_req {row=" << w.row
        << ", rows=" << w.rows << "}" << " | t=" << sc_time_stamp();
    SC_REPORT_INFO(this->name(), oss.str().c_str());

    if (!Tcore_wr_req.nb_write(w)) {
      SC_REPORT_ERROR(this->name(),
                      "route_wr_req: Tcore_wr_req unexpectedly full");
      break;
    }

    // 記錄這一段 write 交易是這個 DMA 在用
    if (wr_owner_ == -1) {
      wr_owner_ = src_ch;
    } else if (wr_owner_ != src_ch) {
      // 理論上不會發生，因為 DRAM 應該一次只給一個 DMA 用
      SC_REPORT_ERROR(this->name(),
                      "route_wr_req: wr_owner_ already set by another DMA (check "
                      "Core_Controller DRAM gating for write)");
    }
  }
}

// ===========================================================================
// route_wr_data: 寫資料 MUX
// ===========================================================================
template <typename T>
void Tcore<T>::route_wr_data() {
  while (true) {
    if (Tcore_wr_data.num_free() <= 0)
      break;

    // 若目前沒有 owner，就看哪個 DMA 真的有 data
    if (wr_owner_ < 0 || wr_owner_ >= NUM_DMA_CH) {
      int data_owner = -1;
      for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
        if (fifo_dma_wr_data[ch].num_available() > 0) {
          if (data_owner == -1) {
            data_owner = ch;
          } else {
            SC_REPORT_ERROR(this->name(),
                            "route_wr_data: multiple DMA channels have wr_data while "
                            "wr_owner_ is invalid (check Core_Controller DRAM gating)");
          }
        }
      }
      if (data_owner == -1)
        break; // 沒人有 data，就先不動
      wr_owner_ = data_owner;
    }

    // 此時 wr_owner_ 應該有效
    if (wr_owner_ < 0 || wr_owner_ >= NUM_DMA_CH)
      break;

    if (fifo_dma_wr_data[wr_owner_].num_available() <= 0)
      break;

    T d;
    if (!fifo_dma_wr_data[wr_owner_].nb_read(d)) {
      SC_REPORT_ERROR(this->name(),
                      "route_wr_data: fifo_dma_wr_data nb_read failed");
      break;
    }

    if (!Tcore_wr_data.nb_write(d)) {
      SC_REPORT_ERROR(this->name(),
                      "route_wr_data: Tcore_wr_data unexpectedly full");
      break;
    }
  }
}

// ===========================================================================
// route_wr_done: 寫完成 DEMUX
// ===========================================================================
template <typename T>
void Tcore<T>::route_wr_done() {
  while (true) {
    if (Tcore_wr_done.num_available() <= 0)
      break;

    bool token = false;
    if (!Tcore_wr_done.nb_read(token)) {
      SC_REPORT_ERROR(this->name(),
                      "route_wr_done: Tcore_wr_done nb_read failed");
      break;
    }

    if (wr_owner_ < 0 || wr_owner_ >= NUM_DMA_CH) {
      SC_REPORT_ERROR(this->name(),
                      "route_wr_done: got wr_done but wr_owner_ is invalid");
      continue;
    }

    if (fifo_dma_wr_done[wr_owner_].num_free() <= 0) {
      SC_REPORT_ERROR(this->name(),
                      "route_wr_done: target DMA wr_done FIFO full");
      break;
    }

    if (!fifo_dma_wr_done[wr_owner_].nb_write(token)) {
      SC_REPORT_ERROR(this->name(),
                      "route_wr_done: fifo_dma_wr_done nb_write failed");
      break;
    }

    // 一筆 write transaction 結束，釋放 owner
    wr_owner_ = -1;
  }
}

// ===========================================================================
// update_real_bufs: 把 shadow commit 到 real bufs
// ===========================================================================
template <typename T>
void Tcore<T>::update_real_bufs() {
  const bool router_finished = sig_Router_recv_done.read();

  bool dma_finished[NUM_DMA_CH];
  bool any_dma_finished = false;
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    dma_finished[ch] = sig_dma_done[ch].read();
    any_dma_finished = any_dma_finished || dma_finished[ch];
  }

  if (!router_finished && !any_dma_finished)
    return;

  // 這一拍每個 DMA 寫到哪一顆 dst_buf?
  int dma_dst_buf[NUM_DMA_CH];
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    dma_dst_buf[ch] =
        dma_finished[ch]
            ? sig_dma_dst_sel[ch].read().to_int()
            : -1;
  }

  // 這一拍 Router RECV 寫到哪一顆 dst_buf?
  int router_dst_buf = -1;
  if (router_finished) {
    router_dst_buf = sig_Router_recv_dst_buf.read().to_int();
    if (router_dst_buf < 0 || router_dst_buf >= NUM_BUFS) {
      SC_REPORT_ERROR(this->name(),
                      "update_real_bufs: Router_recv_dst_buf out of range");
      router_dst_buf = -1;
    }
  }

  // ========= Log 部分 =========
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    if (dma_finished[ch]) {
      std::ostringstream oss;
      oss << "[DMA" << ch << " COMMIT]"
          << " src_buf=" << sig_dma_src_sel[ch].read()
          << " dst_buf=" << sig_dma_dst_sel[ch].read()
          << " src_idx=" << sig_dma_src_idx[ch].read()
          << " dst_idx=" << sig_dma_dst_idx[ch].read()
          << " length=" << sig_dma_length[ch].read()
          << " | t=" << sc_time_stamp();
      SC_REPORT_INFO(this->name(), oss.str().c_str());
    }
  }

  if (router_finished) {
    std::ostringstream oss;
    oss << "[Router RECV COMMIT] tcore=(" << tcore_x.read() << ","
        << tcore_y.read() << ") dst_buf=" << router_dst_buf
        << " flush shadow_router_buf" << " | t=" << sc_time_stamp();
    SC_REPORT_INFO(this->name(), oss.str().c_str());
  }

  // ========= 安全檢查：理論上 scoreboard 不會讓兩個同時寫同一顆 =========
  for (int ch1 = 0; ch1 < NUM_DMA_CH; ++ch1) {
    if (!dma_finished[ch1] || dma_dst_buf[ch1] < 0)
      continue;
    for (int ch2 = ch1 + 1; ch2 < NUM_DMA_CH; ++ch2) {
      if (dma_finished[ch2] && dma_dst_buf[ch2] == dma_dst_buf[ch1]) {
        SC_REPORT_ERROR(this->name(),
                        "update_real_bufs: two DMA channels commit same buf");
      }
    }
    if (router_finished && router_dst_buf >= 0 &&
        dma_dst_buf[ch1] == router_dst_buf) {
      SC_REPORT_ERROR(this->name(),
                      "update_real_bufs: DMA and Router both commit same buf");
    }
  }

  // 小工具：commit 一顆 buffer，來源可以是 DMA 或 Router 的 shadow
  auto commit_one = [&](int idx, bool from_dma) {
    if (idx < 0)
      return;

    std::size_t i = static_cast<std::size_t>(idx);

    // 只有「讀型」buffer 會由 DMA / Router 寫入 real bufs
    const bool is_read_buf =
        (i == BUF_ARRAY_IN || i == BUF_VEC_IN || i == BUF_VEC_W ||
         i == BUF_K || i == BUF_V || i == BUF_Q_SV || i == BUF_RMS);

    if (!is_read_buf)
      return;

    auto &dst_vec = *bufs[i];
    auto &src_vec = from_dma ? shadow_dma_buf[i] : shadow_router_buf[i];
    const std::size_t N = dst_vec.size();

    for (std::size_t k = 0; k < N; ++k) {
      dst_vec[k].write(src_vec[k]);
    }
  };

  // 只 commit 這次真正寫到的那些 buf
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    if (dma_finished[ch])
      commit_one(dma_dst_buf[ch], /*from_dma=*/true);
  }

  if (router_finished)
    commit_one(router_dst_buf, /*from_dma=*/false);
}

// ===========================================================================
// Explicit template instantiation
// ===========================================================================
template class Tcore<sc_dt::sc_int<16>>;
