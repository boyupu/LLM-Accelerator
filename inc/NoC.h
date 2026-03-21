#ifndef CBI_NOC_H
#define CBI_NOC_H

#include "Params.h"
#include "utils.h"
#include <systemc.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <sstream>
#include <vector>

/*
           +------------------------ NoC --------------------------+
Tcore(src) → noc_data_in[src_id] ---搬資料---> noc_data_out[dst_id] → Tcore(dst)
                    ^                                 ^
                    |                                 |
              read from FIFO                   write to FIFO

【本版本重點（你要的行為）】
  1) multicast 的每個目的地都有自己的 Manhattan hop（3 * dist）
     - dst1/dst2(1 hop) 可以先到、dst3(2 hop) 晚到
  2) deliver 改為 per-dst：某個 dst hop 到了、且該 dst 的 FIFO 有空間，就先送該
dst
     - 不再「等所有 dst 都 ready 才一起送」
  3) payload 仍維持「只從 src 讀一次」：
     - NoC 會在內部先把 payload 讀出存起來 (payload_ready)
     - 然後複製投遞到各 dst
  4) full-duplex 規則：
     - 每個 node 同一時間最多一條「當 src」(send)
     - 每個 node 同一時間最多一條「當 dst」(recv)
     - ★但 dst 的 recv_busy 會在「該 dst deliver 完成」後就立刻釋放（不用等整筆
multicast 全部完成）

【Congestion（新增、最小侵入）】
  - 保留你原本的 hop_left = 3*Manhattan 的 timing 語意
  - 但在啟動 transfer 時，額外估算 congestion_wait（排隊等待）並加到 hop_left
  - congestion_wait 的估算依據：每個 router 的每個 output direction 有一個抽象
FIFO(outq)
    - outq 的 service time 會考慮「整條 service time」：3(每 hop pipeline) +
flit_cycles
    - 只把 flit 用在「佔用資源 / 排隊等待」(讓長封包更容易造成塞車)
    - 不把 flit 再加到 base hop（避免與 Router 端搬運重複計算）
*/

template <typename T>
class NoC : public sc_core::sc_module {
public:
  const int lanes_;
  const int nx_;
  const int ny_;
  const int num_nodes_;

  sc_core::sc_in<bool> clk;

  sc_core::sc_fifo_in<NocCmd<T>> *noc_cmd_in;   // from src Router [num_nodes_]
  sc_core::sc_fifo_out<NocCmd<T>> *noc_cmd_out; // to dst Router [num_nodes_]

  sc_core::sc_fifo_in<T> *noc_data_in;   // from src Router [num_nodes_]
  sc_core::sc_fifo_out<T> *noc_data_out; // to dst Router [num_nodes_]

  sc_core::sc_out<bool> noc_busy;

  SC_HAS_PROCESS(NoC);

  NoC(sc_core::sc_module_name name, int lanes = 8, int nx = 2, int ny = 2);
  ~NoC();

private:
  struct DestState {
    int dst_id = -1;
    int hop_left = 0; // 3 * manhattan_dist(src, dst) + congestion_wait
    bool delivered = false;
  };

  struct TransferState {
    NocCmd<T> cmd;
    int src_id = -1;

    bool is_mcast = false;
    int dst_count = 0;
    std::array<DestState, NOC_MCAST_MAX_DESTS> dsts;

    bool payload_ready = false;
    std::vector<T> payload; // len elements
  };

  // -----------------------------
  // Congestion model parameters (使用 Params.h)
  // -----------------------------
  static constexpr int NUM_DIRS = CBI::NoC::NUM_DIRS;
  static constexpr int OUTBUF_DEPTH = CBI::NoC::OUTBUF_DEPTH;

  enum Dir : int { E = 0, W = 1, S = 2, N = 3 };

  int coord_to_id(sc_dt::sc_uint<5> x, sc_dt::sc_uint<5> y) const;

  void id_to_xy(int id, int &x, int &y) const;

  int manhattan_dist_xy(sc_dt::sc_uint<5> sx, sc_dt::sc_uint<5> sy,
                        sc_dt::sc_uint<5> dx, sc_dt::sc_uint<5> dy) const;

  int hop_latency_cycles_unicast(const NocCmd<T> &cmd, sc_dt::sc_uint<5> dx,
                                 sc_dt::sc_uint<5> dy) const;

  // 每 hop 的「資源佔用 service time」
  int hop_service_cycles(int len) const;

  struct HopRef {
    int router_id = -1;
    int dir = 0;
  };

  // XY routing：先走 X，再走 Y
  std::vector<HopRef> build_xy_path(int src_id, int dst_id) const;

  // ----------------------------------------------------------
  // OutQ entry (方案一): ready_at + remaining
  // ----------------------------------------------------------
  struct OutEntry {
    long long ready_at = 0; // 此 hop 最早會使用此 output port 的 cycle
    int remaining = 0;      // service cycles remaining (svc)
  };

  // outq[r][dir]：該 router 的該輸出方向，FIFO 排隊的封包
  // 改為 vector 以支援動態 num_nodes_
  using OutQ =
      std::vector<std::array<std::deque<OutEntry>, NUM_DIRS>>;

  // 給定目前 cycle=now，計算此 output port 把目前 queue
  // 全部服務完後，最早變空的時間點 服務規則：
  //   - 只有 now >= front.ready_at 才能服務（每 cycle 扣 1）
  //   - 一筆服務完 pop，下一筆同理
  long long port_finish_time(const std::deque<OutEntry> &q,
                             long long now) const;

  // 估算 congestion wait（排隊等待）並在 outq 上「預約」資源（push entry）
  int estimate_and_reserve_congestion(OutQ &outq, long long now, int src_id,
                                      int dst_id, int len) const;

  // ----------------------------------------------------------
  // Congestion helpers for MULTICAST (shared prefix only reserve once)
  // ----------------------------------------------------------

  // 只估算 congestion wait，不 reserve
  int estimate_congestion_wait_only(const OutQ &outq, long long now, int src_id,
                                    int dst_id, int len) const;

  // multicast：把所有目的地的 XY path 做 union
  // - 同一條 (router, dir) 只 reserve 一次（shared prefix 不重複佔用）
  // - 方案一的 ready_at：用「shared hop 在路徑中最早的 hi」決定 ready_at = now
  // + 3*min_hi
  void reserve_congestion_mcast_union(
      OutQ &outq, long long now, int src_id,
      const std::array<int, NOC_MCAST_MAX_DESTS> &dst_ids, int dst_count,
      int len) const;

  // 將 multicast cmd 轉成某一個目的地的 unicast cmd
  NocCmd<T> make_unicast_from_mcast(const NocCmd<T> &mc, int di) const;

  void run();
};
#endif