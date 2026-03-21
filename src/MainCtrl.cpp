#include "MainCtrl.h"

// =========================================================================
// buf_busy_ helper（initializer_list 版本：給固定 {0,1} 這種用）
// =========================================================================
bool Core_Controller::any_buf_busy(std::initializer_list<int> bufs) const {
  for (int b : bufs) {
    if (b < 0 || b >= NUM_BUFS) {
      std::ostringstream oss;
      oss << b << " out of range (0.." << (NUM_BUFS - 1) << ")";
      SC_REPORT_ERROR(this->name(), oss.str().c_str());
      continue;
    }
    if (buf_busy_[b])
      return true;
  }
  return false;
}

void Core_Controller::wait_bufs_idle(std::initializer_list<int> bufs) {
  while (any_buf_busy(bufs)) {
    wait_one_cycle();
  }
}

void Core_Controller::mark_bufs_busy(std::initializer_list<int> bufs) {
  for (int b : bufs) {
    if (b < 0 || b >= NUM_BUFS) {
      std::ostringstream oss;
      oss << b << " out of range (0.." << (NUM_BUFS - 1) << ")";
      SC_REPORT_ERROR(this->name(), oss.str().c_str());
      continue;
    }
    if (buf_busy_[b]) {
      std::ostringstream oss;
      oss << "mark_bufs_busy(): buf " << b << " already busy!";
      SC_REPORT_ERROR(this->name(), oss.str().c_str());
    }
    buf_busy_[b] = true;
  }
}

void Core_Controller::mark_bufs_idle(std::initializer_list<int> bufs) {
  for (int b : bufs) {
    if (b < 0 || b >= NUM_BUFS) {
      std::ostringstream oss;
      oss << b << " out of range (0.." << (NUM_BUFS - 1) << ")";
      SC_REPORT_ERROR(this->name(), oss.str().c_str());
      continue;
    }
    buf_busy_[b] = false;
  }
}

// =========================================================================
// buf_busy_ helper（std::vector<int> 版本：給 DMA 動態 used_bufs 用）
// =========================================================================
bool Core_Controller::any_buf_busy(const std::vector<int> &bufs) const {
  for (int b : bufs) {
    if (b < 0 || b >= NUM_BUFS) {
      std::ostringstream oss;
      oss << b << " out of range (0.." << (NUM_BUFS - 1) << ")";
      SC_REPORT_ERROR(this->name(), oss.str().c_str());
      continue;
    }
    if (buf_busy_[b])
      return true;
  }
  return false;
}

void Core_Controller::wait_bufs_idle(const std::vector<int> &bufs) {
  while (any_buf_busy(bufs)) {
    wait_one_cycle();
  }
}

void Core_Controller::mark_bufs_busy(const std::vector<int> &bufs) {
  for (int b : bufs) {
    if (b < 0 || b >= NUM_BUFS) {
      std::ostringstream oss;
      oss << b << " out of range (0.." << (NUM_BUFS - 1) << ")";
      SC_REPORT_ERROR(this->name(), oss.str().c_str());
      continue;
    }
    if (buf_busy_[b]) {
      std::ostringstream oss;
      oss << "mark_bufs_busy(): buf " << b << " already busy!";
      SC_REPORT_ERROR(this->name(), oss.str().c_str());
    }
    buf_busy_[b] = true;
  }
}

void Core_Controller::mark_bufs_idle(const std::vector<int> &bufs) {
  for (int b : bufs) {
    if (b < 0 || b >= NUM_BUFS) {
      std::ostringstream oss;
      oss << b << " out of range (0.." << (NUM_BUFS - 1) << ")";
      SC_REPORT_ERROR(this->name(), oss.str().c_str());
      continue;
    }
    buf_busy_[b] = false;
  }
}

// =========================================================================
// 檢查：所有 submodule + scoreboard 是否都 idle
// =========================================================================
bool Core_Controller::everything_idle() const {
  // 1) Array / Vector 結構
  if (Array_busy.read() || array_reserved_)
    return false;
  if (Vector_busy.read() || vector_reserved_)
    return false;

  // 2) DMA：所有 channel 都必須 idle
  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    if (dma_busy[ch].read() || dma_reserved_[ch])
      return false;
  }

  // 3) Router SEND / RECV + reserved
  if (Router_send_busy.read() || router_send_reserved_)
    return false;
  if (Router_recv_busy.read() || router_recv_reserved_)
    return false;

  // 4) DRAM 狀態
  if (dram_busy_)
    return false;

  // 5) buf-level scoreboard
  for (int b = 0; b < NUM_BUFS; ++b) {
    if (buf_busy_[b])
      return false;
  }

  return true;
}

// =========================================================================
// 在多通道 DMA 架構下，分配一條「目前 idle」的 DMA channel
// =========================================================================
int Core_Controller::alloc_dma_channel() {
  while (true) {
    for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
      if (!dma_busy[ch].read() && !dma_reserved_[ch]) {
        return ch;
      }
    }
    wait_one_cycle();
  }
}

// =========================================================================
// done 追蹤執行緒：Vector_done → 清除軟 busy（reserved）
// =========================================================================
void Core_Controller::track_vector_done() {
  while (true) {
    wait_one_cycle();
    if (Vector_done.read()) {
      vector_reserved_ = false;
      mark_bufs_idle({BUF_VEC_IN, BUF_VEC_W, BUF_VEC_OUT});
    }
  }
}

// =========================================================================
// done 追蹤執行緒：Array_done → 清除軟 busy（reserved）+ 釋放 DRAM
// =========================================================================
void Core_Controller::track_array_done() {
  while (true) {
    wait_one_cycle();
    if (Array_done.read()) {
      array_reserved_ = false;
      mark_bufs_idle({BUF_ARRAY_IN, BUF_ARRAY_OUT});

      // ★★★ Array 使用 DRAM 的 lifetime 在這裡結束 ★★★
      dram_busy_ = false;
    }
  }
}

// =========================================================================
// done 追蹤執行緒：Router_send_done → 清除 SEND 的軟 busy
// =========================================================================
void Core_Controller::track_router_send_done() {
  while (true) {
    wait_one_cycle();
    if (Router_send_done.read()) {
      router_send_reserved_ = false;

      if (current_router_send_buf_ >= 0) {
        mark_bufs_idle({current_router_send_buf_});

        std::ostringstream oss;
        oss << sc_core::sc_time_stamp()
            << " [controller] Router SEND unlock buf="
            << current_router_send_buf_;
        SC_REPORT_INFO(this->name(), oss.str().c_str());

        current_router_send_buf_ = -1;
      }
    }
  }
}

// =========================================================================
// done 追蹤執行緒：Router_recv_done → 清除 RECV 的軟 busy
// =========================================================================
void Core_Controller::track_router_recv_done() {
  while (true) {
    wait_one_cycle();
    if (Router_recv_done.read()) {
      router_recv_reserved_ = false;
    }
  }
}

// =========================================================================
// done 追蹤執行緒：DMA_done → 清除 DMA 的軟 busy + 釋放 buf / DRAM
// =========================================================================
void Core_Controller::track_dma_done() {
  bool prev_done[NUM_DMA_CH]{}; // 記錄各 channel 上一拍的 done

  while (true) {
    wait_one_cycle();
    for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
      bool cur_done = dma_done[ch].read();

      // 只在 done 的「上升沿」處理一次
      if (cur_done && !prev_done[ch]) {
        // 1) 清掉這條 DMA channel 的軟 busy
        dma_reserved_[ch] = false;

        // 2) 若這筆 DMA 有動到 DRAM，釋放 dram_busy_
        if (current_dma_uses_dram_[ch]) {
          if (!dram_busy_) {
            SC_REPORT_ERROR(this->name(),
                            "track_dma_done(): current_dma_uses_dram_[ch] is "
                            "true but dram_busy_ is already false");
          }
          dram_busy_ = false;
          current_dma_uses_dram_[ch] = false;
        }

        // 3) 釋放這筆 DMA 佔用到的 buffer
        if (!current_dma_bufs_[ch].empty()) {
          for (int b : current_dma_bufs_[ch]) {
            if (b < 0 || b >= NUM_BUFS)
              continue;
            if (!buf_busy_[b]) {
              std::ostringstream oss;
              oss << "track_dma_done(): buf " << b
                  << " is not busy when DMA done (ch=" << ch << ")";
              SC_REPORT_ERROR(this->name(), oss.str().c_str());
            }
          }

          mark_bufs_idle(current_dma_bufs_[ch]);
          current_dma_bufs_[ch].clear();
        }
      }

      prev_done[ch] = cur_done;
    }
  }
}

// =========================================================================
// done 追蹤執行緒：Router_recv_buf
// =========================================================================
void Core_Controller::track_router_recv_buf() {
  Router_recv_buf_grant.write(false);
  current_router_recv_buf_ = -1;
  while (true) {
    // 1) 等 RECV 開始
    do {
      wait_one_cycle();
    } while (!Router_recv_busy.read());

    // 2) 等 Router 告訴我們 dst_buf 是誰
    while (!Router_recv_dst_valid.read()) {
      wait_one_cycle();
    }

    const int dstb = Router_recv_dst_buf.read().to_int();
    if (dstb < 0 || dstb >= NUM_BUFS) {
      SC_REPORT_ERROR(this->name(),
                      "track_router_recv_buf(): dstb out of range (0..11)");
      current_router_recv_buf_ = -1;
      Router_recv_buf_grant.write(true);
    } else {
      // ★★★ 3) 等這顆 buf 在 scoreboard 上真的變成 idle ★★★
      while (buf_busy_[dstb]) {
        wait_one_cycle();
      }

      mark_bufs_busy({dstb});
      current_router_recv_buf_ = dstb;

      std::ostringstream oss;
      oss << sc_core::sc_time_stamp()
          << " [controller] Router RECV lock buf=" << dstb;
      SC_REPORT_INFO(this->name(), oss.str().c_str());

      Router_recv_buf_grant.write(true);
    }

    // 4) 等這筆 RECV 完成
    while (!Router_recv_done.read()) {
      wait_one_cycle();
    }

    Router_recv_buf_grant.write(false);

    if (current_router_recv_buf_ >= 0) {
      mark_bufs_idle({current_router_recv_buf_});

      std::ostringstream oss;
      oss << sc_core::sc_time_stamp()
          << " [controller] Router RECV unlock buf=" << current_router_recv_buf_;
      SC_REPORT_INFO(this->name(), oss.str().c_str());
    }

    current_router_recv_buf_ = -1;
  }
}

// =========================================================================
// 等待 A/V 全 idle（包含 reserved）
// =========================================================================
void Core_Controller::wait_idle_AV_with_reservation() {
  while (Array_busy.read() || array_reserved_ || Vector_busy.read() ||
         vector_reserved_) {
    wait_one_cycle();
  }
}

// =========================================================================
// 等待 Router SEND path idle（只看 SEND 那一邊）
// =========================================================================
void Core_Controller::wait_router_send_idle_with_reservation() {
  while (Router_send_busy.read() || router_send_reserved_) {
    wait_one_cycle();
  }
}

// =========================================================================
// 等待 Router RECV path idle（只看 RECV 那一邊）
// =========================================================================
void Core_Controller::wait_router_recv_idle_with_reservation() {
  while (Router_recv_busy.read() || router_recv_reserved_) {
    wait_one_cycle();
  }
}

// =========================================================================
// 小工具：清空 multicast ports
// =========================================================================
void Core_Controller::clear_router_mcast_outputs() {
  Router_is_mcast.write(false);
  Router_mcast_num.write(0);
  for (int i = 0; i < MAX_MCAST_DESTS; ++i) {
    Router_mcast_dst_x[i].write(0);
    Router_mcast_dst_y[i].write(0);
    Router_mcast_dst_buf[i].write(0);
    Router_mcast_dst_idx[i].write(0);
  }
}

// =========================================================================
// 字串工具
// =========================================================================
std::string Core_Controller::trim(const std::string &s) {
  size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos)
    return "";
  size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::vector<std::string> Core_Controller::split_csv(const std::string &line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    out.push_back(trim(tok));
  }
  return out;
}

// =========================================================================
// 解析一行 CSV → Decoded
// =========================================================================
bool Core_Controller::decode_line(const std::string &line, Decoded &out) {
  auto t = split_csv(line);
  if (t.empty())
    return false;
  if (t[0].empty() || t[0][0] == '#')
    return false;

  // ---- ARRAY ----
  if (t[0] == "ARRAY") {
    if (t.size() < 5)
      return false;

    ArrayInstr a;
    a.mode = std::stoi(t[1]);
    a.dim = std::stoi(t[2]);

    if (a.mode == 0 || a.mode == 1) {
      if (t.size() != 5)
        return false;
      a.repeat = std::stoi(t[3]);
      a.weight_addr = std::stoi(t[4]);
    } else if (a.mode == 2 || a.mode == 3) {
      if (t.size() != 6)
        return false;
      a.fir_addr = std::stoi(t[3]);
      a.sec_addr = std::stoi(t[4]);
      a.head_num = std::stoi(t[5]);
    } else {
      SC_REPORT_ERROR(name(), "ARRAY: unsupported MODE");
      return false;
    }

    out.kind = Kind::ARRAY;
    out.a = a;
    return true;
  }

  // ---- VECTOR ----
  if (t[0] == "VECTOR") {
    if (t.size() != 3)
      return false;

    VectorInstr v;
    v.op = std::stoi(t[1]);
    v.dim = std::stoi(t[2]);

    if (v.op < 0 || v.op > 5) {
      SC_REPORT_ERROR(name(), "VECTOR: OP out of range (0..5)");
    }

    out.kind = Kind::VECTOR;
    out.v = v;
    return true;
  }

  // ---- DRAM ----
  if (t[0] == "DRAM") {
    if (t.size() != 5)
      return false;

    DRAMInstr m;
    const std::string rw = t[1];
    m.is_read = (rw == "READ" || rw == "read" || rw == "R");
    m.buf_index = std::stoi(t[2]);
    m.row = std::stoi(t[3]);
    m.rows = std::stoi(t[4]);

    if (m.is_read) {
      if (!(m.buf_index == 0 || m.buf_index == 2 || m.buf_index == 3)) {
        SC_REPORT_ERROR(name(), "DRAM READ: buf_index must be 0/2/3");
      }
    } else {
      if (!(m.buf_index == 1 || m.buf_index == 4 ||
            (m.buf_index >= 5 && m.buf_index <= 11))) {
        SC_REPORT_ERROR(name(), "DRAM WRITE: buf_index must be 1/4/5..11");
      }
    }

    out.kind = Kind::DRAM;
    out.m = m;
    return true;
  }

  // ---- DMA ----
  if (t[0] == "DMA") {
    if (t.size() != 6)
      return false;

    DMAInstr d;
    d.src = std::stoi(t[1]);
    d.src_idx = std::stoi(t[2]);
    d.dst = std::stoi(t[3]);
    d.dst_idx = std::stoi(t[4]);
    d.len = std::stoi(t[5]);
    if (d.src < 0 || d.src > 11 || d.dst < 0 || d.dst > 11) {
      SC_REPORT_ERROR(name(), "DMA: src/dst out of range (0..11)");
    }
    if (d.src == d.dst) {
      SC_REPORT_ERROR(name(), "DMA: src and dst cannot be the same");
    }

    out.kind = Kind::DMA;
    out.d = d;
    return true;
  }

  // ---- NoC ----
  if (t[0] == "NoC" && t.size() == 2 && t[1] == "IN") {
    out.kind = Kind::NOC;
    out.n.is_receive = true;
    return true;
  }

  if (t[0] == "NoC" && t.size() == 8) {
    NocInstr n;
    n.is_receive = false;
    n.src_buf = std::stoi(t[1]);
    n.src_idx = std::stoi(t[2]);
    n.dst_x = std::stoi(t[3]);
    n.dst_y = std::stoi(t[4]);
    n.dst_buf = std::stoi(t[5]);
    n.dst_idx = std::stoi(t[6]);
    n.len = std::stoi(t[7]);

    out.kind = Kind::NOC;
    out.n = n;
    return true;
  }

  // ---- NoC MULTICAST ----
  if (t[0] == "NoC" && t.size() >= 9) {
    int num = std::stoi(t[3]);
    if (num > 0) {
      const std::size_t expect = static_cast<std::size_t>(5 + 4 * num);
      if (t.size() == expect) {
        NocMcastInstr nm;
        nm.src_buf = std::stoi(t[1]);
        nm.src_idx = std::stoi(t[2]);
        nm.num = num;
        nm.dests.clear();
        nm.dests.reserve(static_cast<std::size_t>(num));
        for (int i = 0; i < num; ++i) {
          const std::size_t base = static_cast<std::size_t>(4 + 4 * i);
          NocMcastInstr::Dest d;
          d.dst_x = std::stoi(t[base + 0]);
          d.dst_y = std::stoi(t[base + 1]);
          d.dst_buf = std::stoi(t[base + 2]);
          d.dst_idx = std::stoi(t[base + 3]);
          nm.dests.push_back(d);
        }
        nm.len = std::stoi(t[4 + 4 * num]);

        out.kind = Kind::NOC_MCAST;
        out.nm = nm;
        return true;
      }
    }
  }

  return false;
}

// =========================================================================
// 等待一個時脈正緣
// =========================================================================
void Core_Controller::wait_one_cycle() { wait(clk.posedge_event()); }

// =========================================================================
// Vector：非阻塞啟動（nowait）
// =========================================================================
void Core_Controller::issue_vector_nowait(int mode, int dim) {
  wait_bufs_idle({BUF_VEC_IN, BUF_VEC_W, BUF_VEC_OUT});

  while (Vector_busy.read() || vector_reserved_ || Vector_done.read()) {
    wait_one_cycle();
  }

  mark_bufs_busy({BUF_VEC_IN, BUF_VEC_W, BUF_VEC_OUT});

  vector_mode.write(mode);
  vector_DIM.write(dim);

  std::ostringstream oss;
  oss << sc_core::sc_time_stamp() << " [controller] VECTOR start"
      << " mode=" << mode << " dim=" << dim;
  SC_REPORT_INFO(this->name(), oss.str().c_str());

  vector_reserved_ = true;
  vector_start.write(true);
  wait_one_cycle();
  vector_start.write(false);
}

// =========================================================================
// Array：非阻塞啟動（CASE 0/1）
// =========================================================================
void Core_Controller::issue_array_nowait_case01(int mode, int dim, int repeat,
                                                int waddr) {
  while (dram_busy_) {
    wait_one_cycle();
  }
  dram_busy_ = true;

  wait_bufs_idle({BUF_ARRAY_IN, BUF_ARRAY_OUT});

  while (Array_busy.read() || array_reserved_ || Array_done.read()) {
    wait_one_cycle();
  }

  mark_bufs_busy({BUF_ARRAY_IN, BUF_ARRAY_OUT});

  Array_mode.write(mode);
  Array_DIM.write(dim);
  Array_REPEAT.write(repeat);
  Array_WEIGHT_ADDR.write(waddr);
  Array_FIR_ADDR.write(0);
  Array_SEC_ADDR.write(0);
  Array_head_num.write(0);

  std::ostringstream oss;
  oss << sc_core::sc_time_stamp() << " [controller] ARRAY start"
      << " mode=" << mode << " dim=" << dim << " repeat=" << repeat
      << " waddr=" << waddr;
  SC_REPORT_INFO(this->name(), oss.str().c_str());

  array_reserved_ = true;
  Array_start.write(true);
  wait_one_cycle();
  Array_start.write(false);
}

// =========================================================================
// Array：非阻塞啟動（CASE 2/3）
// =========================================================================
void Core_Controller::issue_array_nowait_case23(int mode, int dim, int fir,
                                                int sec, int head_num) {
  while (dram_busy_) {
    wait_one_cycle();
  }
  dram_busy_ = true;

  wait_bufs_idle({BUF_ARRAY_IN, BUF_ARRAY_OUT});

  while (Array_busy.read() || array_reserved_ || Array_done.read()) {
    wait_one_cycle();
  }

  mark_bufs_busy({BUF_ARRAY_IN, BUF_ARRAY_OUT});

  Array_mode.write(mode);
  Array_DIM.write(dim);
  Array_FIR_ADDR.write(fir);
  Array_SEC_ADDR.write(sec);
  Array_REPEAT.write(0);
  Array_WEIGHT_ADDR.write(0);
  Array_head_num.write(head_num);

  std::ostringstream oss;
  oss << sc_core::sc_time_stamp() << " [controller] ARRAY start"
      << " mode=" << mode << " dim=" << dim << " fir_addr=" << fir
      << " sec_addr=" << sec << " head_num=" << head_num;
  SC_REPORT_INFO(this->name(), oss.str().c_str());

  array_reserved_ = true;
  Array_start.write(true);
  wait_one_cycle();
  Array_start.write(false);
}

// =========================================================================
// DRAM：只給 DRAM READ/WRITE 用的封裝
// =========================================================================
void Core_Controller::kick_dram_and_wait(const DRAMInstr &m) {
  static constexpr int MEM = 31;

  if (m.is_read) {
    kick_dma_and_wait(/*src_sel*/ MEM,
                      /*src_idx*/ m.row,
                      /*dst_sel*/ m.buf_index,
                      /*dst_idx*/ 0,
                      /*length*/ m.rows);
  } else {
    kick_dma_and_wait(/*src_sel*/ m.buf_index,
                      /*src_idx*/ 0,
                      /*dst_sel*/ MEM,
                      /*dst_idx*/ m.row,
                      /*length*/ m.rows);
  }
}

// =========================================================================
// DMA：啟動並等待完成（non-blocking）
// =========================================================================
void Core_Controller::kick_dma_and_wait(int src_sel, int src_idx, int dst_sel,
                                        int dst_idx, int length) {
  static constexpr int MEM = 31;

  std::vector<int> used_bufs;
  bool use_dram = false;

  if (src_sel == MEM || dst_sel == MEM)
    use_dram = true;

  if (src_sel != MEM && src_sel >= 0 && src_sel < NUM_BUFS)
    used_bufs.push_back(src_sel);
  if (dst_sel != MEM && dst_sel >= 0 && dst_sel < NUM_BUFS)
    used_bufs.push_back(dst_sel);

  wait_bufs_idle(used_bufs);

  if (use_dram) {
    while (dram_busy_) {
      wait_one_cycle();
    }
  }

  int ch = alloc_dma_channel();

  current_dma_bufs_[ch] = used_bufs;
  current_dma_uses_dram_[ch] = use_dram;

  mark_bufs_busy(used_bufs);

  if (use_dram) {
    if (dram_busy_) {
      SC_REPORT_ERROR(this->name(),
                      "kick_dma_and_wait(): dram_busy_ still true when "
                      "starting DMA using DRAM");
    }
    dram_busy_ = true;
  }

  dma_src_sel[ch].write(src_sel);
  dma_dst_sel[ch].write(dst_sel);
  dma_src_idx[ch].write(src_idx);
  dma_dst_idx[ch].write(dst_idx);
  dma_length[ch].write(length);

  std::ostringstream oss;
  if (src_sel == MEM) {
    oss << sc_core::sc_time_stamp() << " [controller] DRAM READ"
        << " (ch=" << ch << ")"
        << " row=" << src_idx << " rows=" << length << " -> buf=" << dst_sel;
  } else if (dst_sel == MEM) {
    oss << sc_core::sc_time_stamp() << " [controller] DRAM WRITE"
        << " (ch=" << ch << ")"
        << " buf=" << src_sel << " rows=" << length << " -> row=" << dst_idx;
  } else {
    oss << sc_core::sc_time_stamp() << " [controller] DMA start"
        << " (ch=" << ch << ")"
        << " src_sel=" << src_sel << " dst_sel=" << dst_sel
        << " src_idx=" << src_idx << " dst_idx=" << dst_idx
        << " length=" << length;
  }
  SC_REPORT_INFO(this->name(), oss.str().c_str());

  dma_reserved_[ch] = true;
  dma_start[ch].write(true);
  wait_one_cycle();
  dma_start[ch].write(false);
}

// =========================================================================
// Router：Multicast SEND
// =========================================================================
void Core_Controller::issue_router_mcast_and_wait(const NocMcastInstr &nm) {
  const int srcb = nm.src_buf;
  const int num = nm.num;

  if (num <= 0 || num > MAX_MCAST_DESTS ||
      nm.dests.size() != static_cast<std::size_t>(num)) {
    SC_REPORT_ERROR(name(), "NoC multicast: invalid num/dests (exceed "
                            "MAX_MCAST_DESTS or size mismatch)");
    return;
  }

  wait_bufs_idle({srcb});
  wait_router_send_idle_with_reservation();

  clear_router_mcast_outputs();

  if (nm.src_buf < 0 || nm.src_buf > 11) {
    SC_REPORT_ERROR(name(), "Router MCAST: src_buf out of range (0..11)");
  }
  if (nm.src_buf == BUF_ARRAY_IN || nm.src_buf == BUF_VEC_IN ||
      nm.src_buf == BUF_VEC_W) {
    SC_REPORT_ERROR(name(),
                    "Router MCAST: src_buf cannot be read-only buffers");
  }

  Router_is_send.write(true);
  Router_is_mcast.write(true);

  Router_src_buf.write(nm.src_buf);
  Router_src_idx.write(nm.src_idx);
  Router_length.write(nm.len);

  Router_dst_x.write(nm.dests[0].dst_x);
  Router_dst_y.write(nm.dests[0].dst_y);
  Router_dst_buf.write(nm.dests[0].dst_buf);
  Router_dst_idx.write(nm.dests[0].dst_idx);

  Router_mcast_num.write(num);
  for (int i = 0; i < MAX_MCAST_DESTS; ++i) {
    if (i < num) {
      Router_mcast_dst_x[i].write(nm.dests[i].dst_x);
      Router_mcast_dst_y[i].write(nm.dests[i].dst_y);
      Router_mcast_dst_buf[i].write(nm.dests[i].dst_buf);
      Router_mcast_dst_idx[i].write(nm.dests[i].dst_idx);
    } else {
      Router_mcast_dst_x[i].write(0);
      Router_mcast_dst_y[i].write(0);
      Router_mcast_dst_buf[i].write(0);
      Router_mcast_dst_idx[i].write(0);
    }
  }

  {
    std::ostringstream oss;
    oss << sc_core::sc_time_stamp() << " [controller] Router MCAST SEND"
        << " src_buf=" << nm.src_buf << " src_idx=" << nm.src_idx
        << " len=" << nm.len << " fanout=" << num;
    for (int i = 0; i < num; ++i) {
      oss << " ->(" << nm.dests[i].dst_x << "," << nm.dests[i].dst_y << ")"
          << " dst_buf=" << nm.dests[i].dst_buf
          << " dst_idx=" << nm.dests[i].dst_idx;
    }
    SC_REPORT_INFO(this->name(), oss.str().c_str());
  }

  mark_bufs_busy({srcb});
  current_router_send_buf_ = srcb;
  router_send_reserved_ = true;

  Router_start.write(true);
  wait_one_cycle();
  Router_start.write(false);
}

// =========================================================================
// Router SEND / RECV
// =========================================================================
void Core_Controller::issue_router_and_wait(const NocInstr &n) {
  // CASE A: Router RECEIVE
  if (n.is_receive) {
    wait_router_recv_idle_with_reservation();

    std::ostringstream oss;
    oss << sc_core::sc_time_stamp()
        << " [controller] Router RECEIVE (may overlap with A/V/DMA)";
    SC_REPORT_INFO(this->name(), oss.str().c_str());

    Router_is_send.write(false);
    clear_router_mcast_outputs();

    Router_src_buf.write(0);
    Router_src_idx.write(0);
    Router_dst_buf.write(0);
    Router_dst_idx.write(0);
    Router_length.write(0);
    Router_dst_x.write(0);
    Router_dst_y.write(0);

    router_recv_reserved_ = true;

    Router_start.write(true);
    wait_one_cycle();
    Router_start.write(false);

    while (!Router_recv_buf_grant.read()) {
      wait_one_cycle();
    }

    return;
  }

  // CASE B: SEND
  {
    int srcb = n.src_buf;

    wait_bufs_idle({srcb});
    wait_router_send_idle_with_reservation();

    clear_router_mcast_outputs();
    Router_is_send.write(true);
    Router_src_buf.write(n.src_buf);
    Router_src_idx.write(n.src_idx);
    Router_dst_x.write(n.dst_x);
    Router_dst_y.write(n.dst_y);
    Router_dst_buf.write(n.dst_buf);
    Router_dst_idx.write(n.dst_idx);
    Router_length.write(n.len);

    if (n.src_buf < 0 || n.src_buf > 11 || n.dst_buf < 0 || n.dst_buf > 11) {
      SC_REPORT_ERROR(name(),
                      "Router SEND: src_buf/dst_buf out of range (0..11)");
    }
    if (n.src_buf == BUF_ARRAY_IN || n.src_buf == BUF_VEC_IN ||
        n.src_buf == BUF_VEC_W) {
      SC_REPORT_ERROR(name(),
                      "Router SEND: src_buf cannot be read-only buffers");
    }
    std::ostringstream oss;
    oss << sc_core::sc_time_stamp() << " [controller] Router SEND "
        << " src_buf=" << n.src_buf << " src_idx=" << n.src_idx << " -> ("
        << n.dst_x << "," << n.dst_y << ")"
        << " dst_buf=" << n.dst_buf << " dst_idx=" << n.dst_idx
        << " len=" << n.len;
    SC_REPORT_INFO(this->name(), oss.str().c_str());

    mark_bufs_busy({srcb});
    current_router_send_buf_ = srcb;
    router_send_reserved_ = true;

    Router_start.write(true);
    wait_one_cycle();
    Router_start.write(false);
  }
}

// =========================================================================
// run() 主流程
// =========================================================================
void Core_Controller::run() {
  vector_start.write(false);
  vector_mode.write(0);
  vector_DIM.write(0);

  Array_start.write(false);
  Array_mode.write(0);
  Array_DIM.write(0);
  Array_REPEAT.write(0);
  Array_WEIGHT_ADDR.write(0);
  Array_FIR_ADDR.write(0);
  Array_SEC_ADDR.write(0);
  Array_head_num.write(0);

  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    dma_start[ch].write(false);
    dma_src_sel[ch].write(0);
    dma_dst_sel[ch].write(0);
    dma_src_idx[ch].write(0);
    dma_dst_idx[ch].write(0);
    dma_length[ch].write(0);
  }

  Router_start.write(false);
  Router_is_send.write(false);
  Router_src_buf.write(0);
  Router_dst_buf.write(0);
  Router_src_idx.write(0);
  Router_dst_idx.write(0);
  Router_length.write(0);
  Router_dst_x.write(0);
  Router_dst_y.write(0);

  clear_router_mcast_outputs();

  all_done.write(false);

  std::ifstream fin(csv_path_);
  if (!fin.is_open()) {
    SC_REPORT_ERROR(name(), ("Cannot open CSV: " + csv_path_).c_str());
    while (true)
      wait_one_cycle();
  }

  std::string line;
  unsigned lineno = 0;

  while (std::getline(fin, line)) {
    ++lineno;
    auto s = trim(line);
    if (s.empty() || s[0] == '#')
      continue;

    Decoded inst{};
    if (!decode_line(s, inst)) {
      std::stringstream oss;
      oss << "Decode failed at line " << lineno << ": " << s;
      SC_REPORT_WARNING(name(), oss.str().c_str());
      SC_REPORT_ERROR(name(), "ISA decode error");
      continue;
    }

    switch (inst.kind) {
    case Kind::VECTOR: {
      issue_vector_nowait(inst.v.op, inst.v.dim);
      break;
    }
    case Kind::ARRAY: {
      if (inst.a.mode == 0 || inst.a.mode == 1) {
        issue_array_nowait_case01(inst.a.mode, inst.a.dim, inst.a.repeat,
                                  inst.a.weight_addr);
      } else {
        issue_array_nowait_case23(inst.a.mode, inst.a.dim, inst.a.fir_addr,
                                  inst.a.sec_addr, inst.a.head_num);
      }
      break;
    }
    case Kind::DRAM: {
      kick_dram_and_wait(inst.m);
      break;
    }
    case Kind::DMA: {
      kick_dma_and_wait(inst.d.src, inst.d.src_idx, inst.d.dst, inst.d.dst_idx,
                        inst.d.len);
      break;
    }

    case Kind::NOC_MCAST: {
      issue_router_mcast_and_wait(inst.nm);
      break;
    }

    case Kind::NOC: {
      issue_router_and_wait(inst.n);
      break;
    }
    default:
      break;
    }
  }

  do {
    wait_one_cycle();
  } while (!everything_idle());
  std::ostringstream oss;
  oss << sc_core::sc_time_stamp() << " [controller] ALL DONE"
      << " A_busy=" << Array_busy.read() << " V_busy=" << Vector_busy.read();

  for (int ch = 0; ch < NUM_DMA_CH; ++ch) {
    oss << " dma" << ch << "_busy=" << dma_busy[ch].read();
  }

  oss << " Rs_busy=" << Router_send_busy.read()
      << " Rr_busy=" << Router_recv_busy.read() << " dram_busy=" << dram_busy_;

  for (int b = 0; b < NUM_BUFS; ++b) {
    oss << " buf" << b << "=" << buf_busy_[b];
  }
  SC_REPORT_INFO(this->name(), oss.str().c_str());

  all_done.write(true);

  while (true)
    wait_one_cycle();
}