#include "ArrayUnit/ArrayUnit.h"
#include "mem_types.h"
#include <iostream>
#include <systemc.h>
#include <vector>

template <typename T>
void Array<T>::matrix_vector_mult(
    const std::vector<T> &x, const std::vector<T> &W, int WR, int WC,
    std::vector<T> &y) {
  y.assign(WC, T{});
  for (int c = 0; c < WC; ++c) {
    T acc = 0.0;
    for (int r = 0; r < WR; ++r) 
      acc += (x[r]) * (W[r * WC + c]);
    y[c] = (acc);
  }
}

template <typename T>
void Array<T>::run() {
  // Runtime check instead of static_assert
  if (dram_cols_ != TILE_SIZE * TILE_SIZE) {
    SC_REPORT_ERROR(name(), "Each DRAM row must be 64 (=8x8).");
    return;
  }

  Array_busy.write(false);
  Array_done.write(false);

  while (true) {
    wait(); // 等 clk ↑
    Array_done.write(false);
    if (!Array_start.read()) { // 沒 start 就 idle
      continue;
    }

    Array_busy.write(true);

    const int mode = Array_mode.read();
    const int D_in = DIM.read();
    const int R_in = REPEAT.read();
    const int Waddr = WEIGHT_ADDR.read();

    if ((mode == 0 || mode == 1) && (Waddr < 0 || D_in <= 0 || R_in <= 0)) {
      Array_busy.write(false);
      Array_done.write(true);
      wait();
      Array_done.write(false);

      std::cerr << "[ERROR] Invalid args: Waddr=" << Waddr << " D_in=" << D_in
          << " R_in=" << R_in << std::endl;
      continue;
    }

    switch (mode) {
    case 0:
      handle_mode_0();
      break;
    case 1:
      handle_mode_1();
      break;
    case 2:
      handle_mode_2();
      break;
    case 3:
      handle_mode_3();
      break;
    default:
      // SC_REPORT_ERROR(this->name(), "Array: unsupported Array_mode; skip");
      std::cerr << "[ERROR] Array: unsupported Array_mode;" << std::endl;
      exit(1);
      // break;
    }

    // 一次操作完成，打一拍 done
    Array_busy.write(false);
    Array_done.write(true);
    wait();
    Array_done.write(false);
  }
}

template <typename T>
void Array<T>::handle_mode_0() {
  const int R_in = REPEAT.read();
  const int D_in = DIM.read();
  const int Waddr = WEIGHT_ADDR.read();
  int R = R_in, D = D_in;

  const int max_in_rows = Array_input_buffer.size() / TILE_SIZE;
  const int max_out_cols = Array_output_buffer.size() / TILE_SIZE;
  
  const std::uint32_t rows_req = D * R;
  const int WR = R * TILE_SIZE;
  const int WC = D * TILE_SIZE;

  std::vector<T> W(WR * WC);

  MemRowReadReq<T> rreq{Waddr, rows_req};
  Array_mem_rd_req_rows.write(rreq);

  for (std::uint32_t k = 0; k < rows_req; ++k) {
    const int r_tile = k / D;
    const int d_tile = k % D;

    T tile_buf[TILE_SIZE * TILE_SIZE];
    for (int t = 0; t < TILE_SIZE * TILE_SIZE; ++t) {
      tile_buf[t] = Array_mem_rd_data.read();
    }

    for (int i = 0; i < TILE_SIZE; ++i) {
      for (int j = 0; j < TILE_SIZE; ++j) {
        const int rr = r_tile * TILE_SIZE + i;
        const int cc = d_tile * TILE_SIZE + j;
        W[rr * WC +
          cc] = tile_buf[i * TILE_SIZE + j];
      }
    }
  }

  std::vector<T> x;
  x.reserve(WR);
  for (int i = 0; i < WR; ++i) {
    x.push_back(Array_input_buffer[i].read());
  }

  std::vector<T> y;
  matrix_vector_mult(x, W, WR, WC, y);

  for (int c = 0; c < WC; ++c) {
    Array_output_buffer[c].write(y[c]);
  }
}

template <typename T>
void Array<T>::handle_mode_1() {
  const int R_in = REPEAT.read();
  const int D_in = DIM.read();
  const int Waddr = WEIGHT_ADDR.read();
  int D = D_in, R = R_in;

  const int max_in_rows = Array_input_buffer.size() / TILE_SIZE;
  const int max_out_cols = Array_output_buffer.size() / TILE_SIZE;

  const std::uint32_t rows_req = D * R;
  const int WR = D * TILE_SIZE;
  const int WC = R * TILE_SIZE;

  std::vector<T> W(WR * WC);

  MemRowReadReq<T> rreq{Waddr, rows_req};
  Array_mem_rd_req_rows.write(rreq);

  for (std::uint32_t k = 0; k < rows_req; ++k) {
    const int r_tile = k % D;
    const int d_tile = k / D;

    T tile_buf[TILE_SIZE * TILE_SIZE];
    for (int t = 0; t < TILE_SIZE * TILE_SIZE; ++t) {
      tile_buf[t] = Array_mem_rd_data.read();
    }

    for (int i = 0; i < TILE_SIZE; ++i) {
      for (int j = 0; j < TILE_SIZE; ++j) {
        const int rr = r_tile * TILE_SIZE + i;
        const int cc = d_tile * TILE_SIZE + j;
        W[(rr) * WC + cc] = tile_buf[i * TILE_SIZE + j];
      }
    }
  }

  std::vector<T> x;
  x.reserve((WR));
  for (int i = 0; i < WR; ++i) {
    x.push_back(Array_input_buffer[i].read());
  }

  std::vector<T> y;
  matrix_vector_mult(x, W, WR, WC, y);

  for (int c = 0; c < WC; ++c) {
    Array_output_buffer[c].write(y[c]);
  }
}

template <typename T>
void Array<T>::handle_mode_2() {
  if (FIR_ADDR.read() < 0 || SEC_ADDR.read() < 0 ||
      FIR_ADDR.read() >= dram_rows_ || SEC_ADDR.read() >= dram_rows_) {
    std::cerr << "[ERROR] Invalid FIR_ADDR or SEC_ADDR for mode 2" << std::endl;
  }
  int D = DIM.read();
  const int max_out_cols = Array_output_buffer.size() / TILE_SIZE;
  if (D > max_out_cols) {
    std::cerr << "[ERROR] mode = 2, clip DIM for output" << std::endl;
    D = max_out_cols;
  }
  if (D <= 0) {
    std::cerr << "[ERROR] mode = 2, output dim <= 0" << std::endl;
    return;
  }

  static constexpr int HALF = 32;
  const int WR = 64;
  const int WC = D * TILE_SIZE;
  const std::uint32_t rows_per_half = D * 4;

  std::vector<T> W;
  W.assign(WR * WC, T{});

  // Read upper half
  {
    MemRowReadReq<T> r0{FIR_ADDR.read(), rows_per_half};
    Array_mem_rd_req_rows.write(r0);
    for (std::uint32_t p = 0; p < rows_per_half; ++p) {
      const int col0 = p * 2 + 0;
      const int col1 = p * 2 + 1;
      if (col1 >= WC) {
        SC_REPORT_ERROR(this->name(), "mode = 2, col1 >= WC");
        break;
      }
      T buf[64];
      for (int t = 0; t < 64; ++t)
        buf[t] = Array_mem_rd_data.read();
      for (int r = 0; r < HALF; ++r) {
        W[(r) * WC + (col0)] = buf[r];
        W[(r) * WC + (col1)] = buf[HALF + r];
      }
    }
  }

  // Read lower half
  {
    MemRowReadReq<T> r1{SEC_ADDR.read(), rows_per_half};
    Array_mem_rd_req_rows.write(r1);
    for (std::uint32_t p = 0; p < rows_per_half; ++p) {
      const int col0 = p * 2 + 0;
      const int col1 = p * 2 + 1;
      if (col1 >= WC) {
        std::cerr << "[ERROR] mode = 2, col1 >= WC" << std::endl;
        break;
      }
      T buf[64];
      for (int t = 0; t < 64; ++t)
        buf[t] = Array_mem_rd_data.read();
      for (int r = 0; r < HALF; ++r) {
        const int rr = HALF + r;
        W[(rr) * WC + (col0)] = buf[r];
        W[(rr) * WC + (col1)] = buf[HALF + r];
      }
    }
  }

  // Overwrite column for odd seq_len
  const int seq = seq_len.read();
  if (seq & 1) {
    int h = head_num.read();
    if (h < 0 || h > 31) {
      std::cerr << "[ERROR] mode=2: head_num out of range [0,31]" << std::endl;
      h = (h < 0 ? 0 : 31);
    }
    int col = seq - 1;
    if (col < 0) {
      col = 0;
      std::cerr << "[ERROR] mode=2: seq_len column < 0, clamped to 0" << std::endl;
    }
    if (col >= WC) {
      std::cerr << "[ERROR] mode=2: seq_len column >= WC, clamped to WC-1" << std::endl;
      col = WC - 1;
    }
    const int group = h / 4;
    size_t base = group * 64;
    if (base + 63 < Array_K_buffer.size()) {
      for (int r = 0; r < 64; ++r) {
        const T v = Array_K_buffer[base + r].read();
        W[r * WC + col] = v;
      }
    } else {
      std::cerr << "[ERROR] mode=2: Array_K_buffer out of range" << std::endl;
    }
  }

  std::vector<T> x;
  x.reserve(64);
  for (int i = 0; i < 64; ++i) {
    x.push_back(Array_input_buffer[i].read());
  }

  std::vector<T> y;
  matrix_vector_mult(x, W, WR, WC, y);

  for (int c = 0; c < WC; ++c) {
    Array_output_buffer[c].write(y[c]);
  }
}

template <typename T>
void Array<T>::handle_mode_3() {
  if (FIR_ADDR.read() < 0 || SEC_ADDR.read() < 0 ||
      FIR_ADDR.read() >= dram_rows_ || SEC_ADDR.read() >= dram_rows_) {
    std::cerr << "[ERROR] Invalid FIR_ADDR or SEC_ADDR for mode 3" << std::endl;
  }
  int D = DIM.read();
  const int max_in_rows = Array_input_buffer.size() / TILE_SIZE;
  if (D > max_in_rows) {
    std::cerr << "[ERROR] mode = 3, clip DIM for input" << std::endl;
    D = max_in_rows;
  }
  if (D <= 0) {
    std::cerr << "[ERROR] mode = 3, output dim <= 0" << std::endl;
    return;
  }

  const int WR = D * TILE_SIZE;
  const int WC = 64;
  const std::uint32_t rows_half = D * 4;

  std::vector<T> W;
  W.assign(WR * WC, T{});

  // Read left half
  {
    const std::uint32_t fir_base = FIR_ADDR.read();
    MemRowReadReq<T> rL{fir_base, rows_half};
    Array_mem_rd_req_rows.write(rL);
    for (std::uint32_t p = 0; p < rows_half; ++p) {
      const int r0 = p * 2 + 0;
      const int r1 = p * 2 + 1;
      if (r1 >= WR) {
        std::cerr << "[ERROR] mode = 3, r1 >= WR" << std::endl;
        break;
      }
      T buf[64];
      for (int t = 0; t < 64; ++t)
        buf[t] = Array_mem_rd_data.read();
      for (int c = 0; c < 32; ++c) {
        W[r0 * WC + c] = buf[c];
        W[r1 * WC + c] = buf[32 + c];
      }
    }
  }

  // Read right half
  {
    const std::uint32_t sec_base = SEC_ADDR.read();
    MemRowReadReq<T> rR{sec_base, rows_half};
    Array_mem_rd_req_rows.write(rR);
    for (std::uint32_t p = 0; p < rows_half; ++p) {
      const int r0 = p * 2 + 0;
      const int r1 = p * 2 + 1;
      if (r1 >= WR) {
        std::cerr << "[ERROR] mode = 3, r1 >= WR" << std::endl;
        break;
      }
      T buf[64];
      for (int t = 0; t < 64; ++t)
        buf[t] = Array_mem_rd_data.read();
      for (int c = 0; c < 32; ++c) {
        const int cc = 32 + c;
        W[r0 * WC + cc] = buf[c];
        W[r1 * WC + cc] = buf[32 + c];
      }
    }
  }

  // Overwrite row for odd seq_len
  const int seq = seq_len.read();
  if (seq & 1) {
    int h = head_num.read();
    if (h < 0 || h > 31) {
      std::cerr << "[ERROR] mode=3: head_num out of range [0,31]" << std::endl;
      h = (h < 0 ? 0 : 31);
    }
    int row = seq - 1;
    const int group = h / 4;
    const size_t base = group * 64;
    if (base + 63 < Array_V_buffer.size()) {
      for (int c = 0; c < 64; ++c) {
        const T v = Array_V_buffer[base + c].read();
        W[row * WC + c] = v;
      }
    } else {
      std::cerr << "[ERROR] mode=3: Array_V_buffer out of range" << std::endl;
      exit(1);
    }
  }

  std::vector<T> x;
  x.reserve(WR);
  for (int i = 0; i < WR; ++i) {
    x.push_back(Array_input_buffer[i].read());
  }

  std::vector<T> y;
  matrix_vector_mult(x, W, WR, WC, y);

  for (int c = 0; c < WC; ++c) {
    Array_output_buffer[c].write(y[c]);
  }
}

// Explicit template instantiation
template class Array<sc_dt::sc_int<16>>;
