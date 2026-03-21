// /home/wilson/SystemC/include/Core_Controller.h
#ifndef CBI_CORE_CONTROLLER_H
#define CBI_CORE_CONTROLLER_H

#include \"Params.h\"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>
#include <sysc/utils/sc_report.h>
#include <systemc.h>
#include <vector>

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
 * Core_Controller
 * ===================================================================================
 * 【角色 / 系統責任】
 *   - 從 CSV (TcoreX.csv) 逐行讀取指令
 *   - 解析成結構（ARRAY / VECTOR / DRAM / DMA / NoC）
 *   - 依序執行：一條指令「發完 + 等自己該等的事件」才讀下一條
 *
 * 【Hazard 管理（buf-level scoreboard）】
 *   - 以 buf index (0..11) 建立 buf_busy_[b]：
 *       true  = 有某個 module 正在使用這個 buffer
 *       false = buffer 空閒，可被新的 module 使用
 *   - Array / Vector / DMA / Router SEND 在啟動前：
 *       1) 先查詢自己會用到的 buffer，呼叫 wait_bufs_idle(...) 等到全 idle
 *       2) 啟動後立刻 mark_bufs_busy(...) 標記為 busy
 *       3) 等到對應 done（或完成點）再 mark_bufs_idle(...) 釋放
 *
 * 【各單元行為摘要】
 *   - Array / Vector：
 *       * 非阻塞啟動（nowait）
 *       * 啟動條件：
 *           - 自己使用的 buffer（Array: 0/1，Vector: 2/3/4）皆為 idle
 *           - 自己 module 的 busy / reserved 為 false
 *       * 不再硬性等待 DMA / Router idle，只要 buffer 不衝突就可與 DMA / Router
 * 並行
 *
 *   - DMA / DRAM：
 *       * 所有 DRAM READ/WRITE 都包成一筆 DMA 交易（MEM = 31）
 *       * 單一 DMA 通道：同一時間最多一筆交易（透過 wait_dma_idle() 確保）
 *       * 啟動前：
 *           - 用 buf_busy_ 確認此次 src/dst 對應的 buffer 沒人用
 *           - 用 dma_busy 確認沒有其他 DMA 在跑
 *       * 啟動後：
 *           - 等 dma_done 拉高才釋放這次使用到的 buffer
 *
 *   - Router：
 *       * Router 模組本身有 SEND / RECV 兩條 FSM，可 full-duplex
 *       * Core_Controller 端的策略目前仍偏保守：
 *           - issue_router_and_wait() 一定在「DMA idle + Array/Vector idle」
 *             的前提下才啟動 Router（也就是 Router 和 A/V/DMA 不平行）
 *           - SEND 另外利用 buf_busy_ 保護 src_buf 的 buffer hazard
 *           - RECV 僅靠 Router 自身的 busy/reserved，不碰 buffer scoreboard
 *
 * 【reserved 旗標】
 *   - vector_reserved_ / array_reserved_
 *   - router_send_reserved_ / router_recv_reserved_
 *   用途：
 *     - 在 start pulse 拉出去之後、外部 busy 尚未拉起的那幾拍，
 *       先用 reserved 擋 re-entrance，同時搭配 track_xxx_done() 在 done
 * 時清掉。
 *
 * ===================================================================================
 */

class Core_Controller : public sc_core::sc_module {
public:
  SC_HAS_PROCESS(Core_Controller);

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
  bool buf_busy_[NUM_BUFS]{};          // true = 有某個 module 在用這個 buf

  // =========================================================================
  // Ports：系統時脈
  // =========================================================================
  sc_core::sc_in<bool> clk;

  // ====== 全部完成旗標 ======
  sc_core::sc_out<bool> all_done; // 高=全部 CSV 指令皆已執行完成

  // =========================================================================
  // Vector 控制腳位（對齊 Vector.h）
  // =========================================================================
  sc_core::sc_out<bool> vector_start;
  sc_core::sc_out<int> vector_mode;
  sc_core::sc_out<int> vector_DIM;
  sc_core::sc_in<bool> Vector_busy;
  sc_core::sc_in<bool> Vector_done;

  // =========================================================================
  // Array 控制腳位（對齊 Array.h）
  // =========================================================================
  sc_core::sc_out<bool> Array_start;
  sc_core::sc_out<int> Array_mode;
  sc_core::sc_out<int> Array_DIM;
  sc_core::sc_out<int> Array_REPEAT;
  sc_core::sc_out<int> Array_WEIGHT_ADDR;
  sc_core::sc_out<int> Array_FIR_ADDR;
  sc_core::sc_out<int> Array_SEC_ADDR;
  sc_core::sc_out<int> Array_head_num; // 對應 Array.h 的 head_num（mode 2/3）
  sc_core::sc_in<bool> Array_busy;
  sc_core::sc_in<bool> Array_done;

  // =========================================================================
  // DMA 控制腳位（多通道版，0..NUM_DMA_CH-1）
  // =========================================================================
  sc_core::sc_out<bool> dma_start[NUM_DMA_CH];
  sc_core::sc_in<bool> dma_busy[NUM_DMA_CH];
  sc_core::sc_in<bool> dma_done[NUM_DMA_CH];
  sc_core::sc_out<sc_dt::sc_uint<5>> dma_src_sel[NUM_DMA_CH];
  sc_core::sc_out<sc_dt::sc_uint<5>> dma_dst_sel[NUM_DMA_CH];
  sc_core::sc_out<int> dma_src_idx[NUM_DMA_CH];
  sc_core::sc_out<int> dma_dst_idx[NUM_DMA_CH];
  sc_core::sc_out<int> dma_length[NUM_DMA_CH];

  // =========================================================================
  // Router 控制腳位（對齊新版 Router）
  // =========================================================================
  sc_core::sc_out<bool> Router_start;
  sc_core::sc_out<bool> Router_is_send;

  // ===== Multicast extension (Controller -> Router) =====
  // 讓 Router/NoC 可以「一次 SEND、多點送達」（真正 multicast）
  static constexpr int MAX_MCAST_DESTS = CBI::Router::MAX_MCAST_DESTS;

  sc_core::sc_out<bool> Router_is_mcast; // 1=multicast, 0=unicast/recv
  sc_core::sc_out<sc_dt::sc_uint<7>>
      Router_mcast_num; // fanout count (<= MAX_MCAST_DESTS)

  sc_core::sc_out<sc_dt::sc_uint<5>> Router_mcast_dst_x[MAX_MCAST_DESTS];
  sc_core::sc_out<sc_dt::sc_uint<5>> Router_mcast_dst_y[MAX_MCAST_DESTS];
  sc_core::sc_out<sc_dt::sc_uint<4>> Router_mcast_dst_buf[MAX_MCAST_DESTS];
  sc_core::sc_out<sc_dt::sc_uint<16>> Router_mcast_dst_idx[MAX_MCAST_DESTS];

  sc_core::sc_out<sc_dt::sc_uint<4>> Router_src_buf;
  sc_core::sc_out<sc_dt::sc_uint<4>> Router_dst_buf;
  sc_core::sc_out<sc_dt::sc_uint<16>> Router_src_idx;
  sc_core::sc_out<sc_dt::sc_uint<16>> Router_dst_idx;
  sc_core::sc_out<sc_dt::sc_uint<16>> Router_length;
  sc_core::sc_out<sc_dt::sc_uint<5>> Router_dst_x;
  sc_core::sc_out<sc_dt::sc_uint<5>> Router_dst_y;

  // ★ 新版：四個 busy/done（send / recv 各一組）
  sc_core::sc_in<bool> Router_send_busy;
  sc_core::sc_in<bool> Router_send_done;
  sc_core::sc_in<bool> Router_recv_busy;
  sc_core::sc_in<bool> Router_recv_done;

  // ★ Router RECV 目的 buffer 回報（由 Router 根據 NoC cmd 告訴 Controller）
  sc_core::sc_in<sc_dt::sc_uint<4>> Router_recv_dst_buf;
  sc_core::sc_in<bool> Router_recv_dst_valid;
  sc_out<bool> Router_recv_buf_grant; // Controller → Router

  Core_Controller(
      sc_core::sc_module_name name,
      const std::string &csv_path = "/home/wilson/SystemC/ISA/Tcore0.csv")
      : sc_module(name), csv_path_(csv_path) {
    SC_THREAD(run);
    sensitive << clk.pos();
    dont_initialize();

    SC_THREAD(track_vector_done);
    SC_THREAD(track_array_done);
    SC_THREAD(track_router_send_done);
    SC_THREAD(track_router_recv_done);
    SC_THREAD(track_router_recv_buf);
    SC_THREAD(track_dma_done); // ★ 新增：追蹤 dma_done
  }

  // =========================================================================
  // buf_busy_ helper（initializer_list 版本：給固定 {0,1} 這種用）
  // =========================================================================
  bool any_buf_busy(std::initializer_list<int> bufs) const;
  void wait_bufs_idle(std::initializer_list<int> bufs);
  void mark_bufs_busy(std::initializer_list<int> bufs);
  void mark_bufs_idle(std::initializer_list<int> bufs);

  // =========================================================================
  // buf_busy_ helper（std::vector<int> 版本：給 DMA 動態 used_bufs 用）
  // =========================================================================
  bool any_buf_busy(const std::vector<int> &bufs) const;
  void wait_bufs_idle(const std::vector<int> &bufs);
  void mark_bufs_busy(const std::vector<int> &bufs);
  void mark_bufs_idle(const std::vector<int> &bufs);

  // =========================================================================
  // 檢查：所有 submodule + scoreboard 是否都 idle
  // =========================================================================
  bool everything_idle() const;

private:
  // =========================================================================
  // 小工具：等 DMA idle（僅關心 dma_busy）
  // =========================================================================

  // 在多通道 DMA 架構下，分配一條「目前 idle」的 DMA channel
  int alloc_dma_channel();

  // done 追蹤執行緒
  void track_vector_done();
  void track_array_done();
  void track_router_send_done();
  void track_router_recv_done();
  void track_dma_done();
  void track_router_recv_buf();

  // 等待 A/V 全 idle（包含 reserved）
  void wait_idle_AV_with_reservation();
  // 等待 Router SEND path idle
  void wait_router_send_idle_with_reservation();
  // 等待 Router RECV path idle
  void wait_router_recv_idle_with_reservation();
  // 清空 multicast ports
  void clear_router_mcast_outputs();

  // =========================================================================
  // 內部「軟 busy」旗標
  // =========================================================================
  bool vector_reserved_{false};
  bool array_reserved_{false};
  bool router_send_reserved_{false};
  bool router_recv_reserved_{false};
  // 目前這筆 Router SEND 佔用的 buffer 編號（-1 代表目前沒有）
  int current_router_send_buf_{-1};
  // 目前這筆 Router RECV 佔用的 buffer 編號（-1 代表目前沒有）
  int current_router_recv_buf_{-1};
  // ★ 新增：DRAM busy（僅用在 DRAM READ/WRITE）
  bool dram_busy_{false};

  // ★ DMA scoreboard 用：
  //   - dma_reserved_：start 已經發出去，但 dma_busy 尚未拉起的短暫區間
  //   - current_dma_bufs_：這筆 DMA 佔用到的 local buffer 編號
  //   - current_dma_uses_dram_：這筆 DMA 是否動到 MEM（DRAM）
  bool dma_reserved_[NUM_DMA_CH]{};               // per-channel 軟 busy
  std::vector<int> current_dma_bufs_[NUM_DMA_CH]; // per-channel 佔用的 buf
  bool current_dma_uses_dram_[NUM_DMA_CH]{};      // per-channel 是否碰 DRAM

  // =========================================================================
  // 指令種類列舉 & 統一容器（解碼產物）
  // =========================================================================
  enum class Kind { ARRAY, VECTOR, DRAM, DMA, NOC, NOC_MCAST };

  struct ArrayInstr {
    int mode{0};   // 0..3
    int dim{0};    // 四種模式共用
    int repeat{0}; // mode 0/1
    int weight_addr{0};
    int fir_addr{0}; // mode 2/3
    int sec_addr{0};
    int head_num{0}; // mode 2/3: multi-head index
  };

  struct VectorInstr {
    int op{0}; // 0..5
    int dim{0};
  };

  struct DRAMInstr {
    bool is_read{true}; // true=READ, false=WRITE
    int buf_index{0};
    int row{0};
    int rows{0};
  };

  struct DMAInstr {
    int src{0};
    int src_idx{0};
    int dst{0};
    int dst_idx{0};
    int len{0};
  };

  struct NocInstr {
    bool is_receive{false}; // true = NoC,IN
    int src_buf{0};
    int src_idx{0};
    int dst_x{0};
    int dst_y{0};
    int dst_buf{0};
    int dst_idx{0};
    int len{0};
  };

  struct NocMcastInstr {
    int src_buf{0};
    int src_idx{0};
    int num{0}; // multicast fanout count
    struct Dest {
      int dst_x{0};
      int dst_y{0};
      int dst_buf{0};
      int dst_idx{0};
    };
    std::vector<Dest> dests; // size == num
    int len{0};
  };

  struct Decoded {
    Kind kind;
    ArrayInstr a;
    VectorInstr v;
    DRAMInstr m;
    DMAInstr d;
    NocInstr n;
    NocMcastInstr nm;
  };

  std::string csv_path_;

  // =========================================================================
  // 字串工具
  // =========================================================================
  static std::string trim(const std::string &s);
  static std::vector<std::string> split_csv(const std::string &line);

  // =========================================================================
  // 解析一行 CSV → Decoded
  // =========================================================================
  bool decode_line(const std::string &line, Decoded &out);

  // =========================================================================
  // 等待一個時脈正緣
  // =========================================================================
  void wait_one_cycle();

  // =========================================================================
  // Vector：非阻塞啟動（nowait）
  // =========================================================================
  void issue_vector_nowait(int mode, int dim);

  // =========================================================================
  // Array：非阻塞啟動（CASE 0/1）
  // =========================================================================
  void issue_array_nowait_case01(int mode, int dim, int repeat, int waddr);

  // =========================================================================
  // Array：非阻塞啟動（CASE 2/3）
  // =========================================================================
  void issue_array_nowait_case23(int mode, int dim, int fir, int sec,
                                 int head_num);

  // =========================================================================
  // DRAM：只給 DRAM READ/WRITE 用的封裝
  // =========================================================================
  void kick_dram_and_wait(const DRAMInstr &m);

  // =========================================================================
  // DMA：啟動並等待完成（non-blocking）
  // =========================================================================
  void kick_dma_and_wait(int src_sel, int src_idx, int dst_sel, int dst_idx,
                         int length);

  // =========================================================================
  // Router：Multicast SEND
  // =========================================================================
  void issue_router_mcast_and_wait(const NocMcastInstr &nm);

  // =========================================================================
  // Router SEND / RECV
  // =========================================================================
  void issue_router_and_wait(const NocInstr &n);

  // =========================================================================
  // run() 主流程
  // =========================================================================
  void run();
};

#endif // CORE_CONTROLLER_H