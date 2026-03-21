#ifndef CBI_PARAMS_H
#define CBI_PARAMS_H

/**
 * @file Params.h
 * @brief 集中定義各個模組的靜態常量與不可變參數
 *
 * 本檔案收集了 CBI 專案中各類別的：
 *   1. static constexpr 編譯期常量
 *   2. inline static 可調整但通常不會在運行時更改的參數
 *
 * 使用方式：
 *   #include "constants.h"
 *   使用 CBI::XXX 來存取常量
 */

namespace CBI {

// ===========================================================================
// 全域常量 (Global Constants)
// ===========================================================================

/// NoC multicast 最大目的地數量
inline constexpr int NOC_MCAST_MAX_DESTS = 64;

// ===========================================================================
// Buffer 索引常量 (Buffer Index Constants)
// ===========================================================================
// 這些常量定義了 Tcore 內部 buffer 的索引編號
// 目前在 TCore.h, MainCtrl.h 中重複定義，統一在此

namespace Buffer {
inline constexpr int ARRAY_IN = 0;   ///< Array 輸入 buffer (2048)
inline constexpr int ARRAY_OUT = 1;  ///< Array 輸出 buffer (2048)
inline constexpr int VEC_IN = 2;     ///< Vector 輸入 buffer (2048)
inline constexpr int VEC_W = 3;      ///< Vector 權重 buffer (2048)
inline constexpr int VEC_OUT = 4;    ///< Vector 輸出 buffer (2048)
// Buffer 5, 6 保留
inline constexpr int K = 7;          ///< K buffer (2048)
inline constexpr int V = 8;          ///< V buffer (2048)
inline constexpr int Q_SV = 9;       ///< Q/SV buffer (2048)
inline constexpr int RMS = 10;       ///< RMS buffer (2048)
// Buffer 11 保留

inline constexpr int NUM_BUFS = 12;  ///< 總 buffer 數量
} // namespace Buffer

// ===========================================================================
// DMA 常量 (DMA Constants)
// ===========================================================================

namespace DMA {
inline constexpr int NUM_CHANNELS = 3;   ///< 每顆 Tcore 的 DMA 通道數
inline constexpr int SEL_MEM = 31;       ///< 選擇 MEM 的 selector 值
inline constexpr int DEFAULT_RBW = 8;    ///< 預設讀取頻寬
inline constexpr int DEFAULT_WBW = 8;    ///< 預設寫入頻寬
inline constexpr int DEFAULT_OVERHEAD = 5; ///< 預設延遲開銷
} // namespace DMA

// ===========================================================================
// DRAM 常量 (DRAM Constants)
// ===========================================================================

namespace DRAM {
inline constexpr int FIELD_WIDTH = 15;   ///< CSV 欄位固定寬度
inline constexpr int PRECISION = 8;      ///< 小數位數
inline constexpr char COMMA = ',';       ///< CSV 分隔符
inline constexpr char NEWLINE = '\n';    ///< 換行符
} // namespace DRAM

// ===========================================================================
// Array 常量 (Array Unit Constants)
// ===========================================================================

namespace Array {
inline constexpr int TILE_SIZE = 8;           ///< Tile 大小
inline constexpr int INPUT_BUFFER_SIZE = 2048;
inline constexpr int OUTPUT_BUFFER_SIZE = 2048;
inline constexpr int K_BUFFER_SIZE = 2048;
inline constexpr int V_BUFFER_SIZE = 2048;
} // namespace Array

// ===========================================================================
// Vector 延遲參數 (Vector Unit Latency Parameters)
// ===========================================================================
// 這些值可以根據硬體特性調整，但在模擬過程中通常保持不變

namespace Vector {
/// RMS 固定延遲 (cycles)
inline int rms_latency = 951;

/// ROPE 每 128 elements 的延遲 (cycles)
inline int rope_latency = 22;
/// ROPE 固定開銷 (cycles)
inline int rope_overhead = 3;

/// SiLU 每 128 elements 的延遲 (cycles)
inline int silu_latency = 20;
/// SiLU 固定開銷 (cycles)
inline int silu_overhead = 23;

/// Softmax 每 128 elements 的延遲 (cycles)
inline int softmax_latency = 69;
/// Softmax 固定開銷 (cycles)
inline int softmax_overhead = 244;

/// Element-wise Add 每 128 elements 的延遲 (cycles)
inline int add_latency = 11;
/// Element-wise Mul 每 128 elements 的延遲 (cycles)
inline int mul_latency = 11;
/// Element-wise 操作固定開銷 (cycles)
inline int elementwise_overhead = 14;

/// MAC 固定開銷 (cycles)
inline int MAC = 980;
} // namespace Vector

// ===========================================================================
// NoC 常量 (NoC Constants)
// ===========================================================================

namespace NoC {
inline constexpr int NUM_DIRS = 4;       ///< 方向數量 (E, W, S, N)
inline constexpr int OUTBUF_DEPTH = 4;   ///< Output buffer 深度
inline constexpr int DEFAULT_LANES = 8;  ///< 預設 lanes 數量
inline constexpr int DEFAULT_NX = 2;     ///< 預設 X 方向節點數
inline constexpr int DEFAULT_NY = 2;     ///< 預設 Y 方向節點數
} // namespace NoC

// ===========================================================================
// Router 常量 (Router Constants)
// ===========================================================================

namespace Router {
inline constexpr int MAX_MCAST_DESTS = 64; ///< Multicast 最大目的地數量
inline constexpr int NOC_LANES = 8;        ///< NoC lanes 數量
} // namespace Router

// ===========================================================================
// Simulator FIFO 深度 (Simulator FIFO Depths)
// ===========================================================================

namespace Simulator {
// DRAM ↔ Tcore FIFO 深度
inline constexpr int FIFO_RD_REQ_DEPTH = 64;
inline constexpr int FIFO_RD_DATA_DEPTH = 128;
inline constexpr int FIFO_WR_REQ_DEPTH = 64;
inline constexpr int FIFO_WR_DATA_DEPTH = 128;
inline constexpr int FIFO_WR_DONE_DEPTH = 64;

// NoC ↔ Tcore FIFO 深度
inline constexpr int FIFO_NOC_CMD_TO_NOC_DEPTH = 128;
inline constexpr int FIFO_NOC_DATA_TO_NOC_DEPTH = 2048;
inline constexpr int FIFO_NOC_CMD_FROM_NOC_DEPTH = 128;
inline constexpr int FIFO_NOC_DATA_FROM_NOC_DEPTH = 2048;
} // namespace Simulator

// ===========================================================================
// 預設系統參數 (Default System Parameters)
// ===========================================================================

namespace System {
inline constexpr int DEFAULT_DRAM_ROWS = 1024;
inline constexpr int DEFAULT_DRAM_COLS = 64;
inline constexpr int DEFAULT_VSIZE = 2048;  ///< Vector 預設大小
} // namespace System

} // namespace CBI

#endif // CBI_PARAMS_H
