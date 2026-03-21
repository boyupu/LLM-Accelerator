#ifndef CBI_UTILS_H
#define CBI_UTILS_H
#include <array>
#include <cstdint>
#include <ostream>
#include <systemc>

// ============================================================
// DRAM row-based requests
// ============================================================
// 語意：請求 [row, row + rows) 這個「列區間」
// 每一列都含有完整的 COLS 個元素（由 DRAM 的模板參數提供）
template <typename T> struct MemRowReadReq {
  std::uint32_t row;  // 起始列（0-based）
  std::uint32_t rows; // 要讀多少列（每列完整 COLS 個元素）
};

template <typename T> struct MemRowWriteReq {
  std::uint32_t row;  // 起始列（0-based）
  std::uint32_t rows; // 要寫多少列（每列完整 COLS 個元素）
};

// --- 為 SystemC 的 sc_fifo << 友好，定義可列印 ---
template <typename T>
inline std::ostream &operator<<(std::ostream &os, const MemRowReadReq<T> &r) {
  os << "{row=" << r.row << ", rows=" << r.rows << "}";
  return os;
}

template <typename T>
inline std::ostream &operator<<(std::ostream &os, const MemRowWriteReq<T> &r) {
  os << "{row=" << r.row << ", rows=" << r.rows << "}";
  return os;
}

// ============================================================
// NoC command types
// ============================================================

// ★ 統一 multicast 上限（使用 Params.h）
#include "Params.h"
static constexpr int NOC_MCAST_MAX_DESTS = CBI::NOC_MCAST_MAX_DESTS;

// multicast 目的地項目
struct NocMcastDest {
  sc_dt::sc_uint<5> dst_x;
  sc_dt::sc_uint<5> dst_y;
  sc_dt::sc_uint<4> dst_buf;  // 0..11
  sc_dt::sc_uint<16> dst_idx; // 起始 index
};

inline std::ostream &operator<<(std::ostream &os, const NocMcastDest &d) {
  os << "{(" << d.dst_x << "," << d.dst_y << ")"
     << " dst_buf=" << d.dst_buf << " dst_idx=" << d.dst_idx << "}";
  return os;
}

// NoC cmd：同時支援 unicast 與 multicast
// - unicast: is_mcast=false，使用 dst_x/dst_y/dst_buf/dst_idx
// - multicast: is_mcast=true，mcast_num>0，使用 mcast_dsts[0..mcast_num-1]
template <typename T> struct NocCmd {
  // ---- src coordinate ----
  sc_dt::sc_uint<5> src_x;
  sc_dt::sc_uint<5> src_y;

  // ---- unicast dst coordinate ----
  sc_dt::sc_uint<5> dst_x;
  sc_dt::sc_uint<5> dst_y;

  // ---- buffer selection ----
  sc_dt::sc_uint<4> src_buf; // 0..11 對應 Tcore 裡的 bufs[]
  sc_dt::sc_uint<4> dst_buf;

  // ---- indices & length ----
  sc_dt::sc_uint<16> src_idx; // 起始 index（0..2047 或 0..511）
  sc_dt::sc_uint<16> dst_idx;
  sc_dt::sc_uint<16> length; // 要搬多少個 T 元素

  // ---- multicast extension ----
  bool is_mcast{false};           // 預設 unicast
  sc_dt::sc_uint<7> mcast_num{0}; // fanout（<= NOC_MCAST_MAX_DESTS）
  std::array<NocMcastDest, NOC_MCAST_MAX_DESTS> mcast_dsts{};
};

// --- 為 SystemC 的 sc_fifo << 友好，定義可列印 ---
template <typename T>
inline std::ostream &operator<<(std::ostream &os, const NocCmd<T> &cmd) {
  os << "NocCmd{"
     << "src=(" << cmd.src_x << "," << cmd.src_y << "), "
     << "src_buf=" << cmd.src_buf << ", src_idx=" << cmd.src_idx
     << ", length=" << cmd.length;

  if (!cmd.is_mcast) {
    os << ", dst=(" << cmd.dst_x << "," << cmd.dst_y << ")"
       << ", dst_buf=" << cmd.dst_buf << ", dst_idx=" << cmd.dst_idx;
  } else {
    os << ", MCAST num=" << cmd.mcast_num << " [";
    const int n = static_cast<int>(cmd.mcast_num.to_uint());
    for (int i = 0; i < n && i < NOC_MCAST_MAX_DESTS; ++i) {
      if (i)
        os << ", ";
      os << cmd.mcast_dsts[i];
    }
    os << "]";
  }

  os << "}";
  return os;
}
#endif