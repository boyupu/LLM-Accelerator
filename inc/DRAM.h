#ifndef CBI_DRAM_H
#define CBI_DRAM_H

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <ios>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <systemc.h>
#include <vector>

#include <utils.h>
#include <sysc/utils/sc_report.h>



/*
  File-backed DRAM model (ROWS x COLS), row-range I/O.

  ── 檔案格式（固定版式，定長列/欄，便於 seek）──
  * 每個數值欄位固定寬度 WIDTH（預設 15），固定小數位 PREC（預設
  8），showpos，fixed。
  * 欄與欄之間以 ',' 分隔（最後一欄後面沒有逗號）。
  * 每列結尾 '\n'（LF）。
  * 因為每欄位寬與每列長度固定，可 O(1) 直接 seek 任意列/欄。

  例：WIDTH=15, PREC=8
  列長 = COLS*WIDTH + (COLS-1)*1 + 1
*/

// 模板參數：
// T : 資料型態（例如 float）
// ROWS : 模擬 DRAM 的總列數
// COLS : 每列欄位數（需與系統陣列/匯流排寬度對齊）
template <typename T>
class DRAM : public sc_core::sc_module {
public:
  // === Ports ===
  sc_core::sc_in<bool> clk; // 時脈輸入，用於同步 read/write 執行緒
  sc_core::sc_out<bool>
      dram_rd_busy; // 讀通道 Busy 指示（true 表示 DRAM 正在處理讀取）
  sc_core::sc_out<bool>
      dram_wr_busy; // 寫通道 Busy 指示（true 表示 DRAM 正在處理寫入）

  // Row-range Read channel
  sc_core::sc_fifo_in<MemRowReadReq<T>>
      rd_req_rows; // 讀請求 FIFO：包含起始 row 與連續 rows 數
  sc_core::sc_fifo_out<T>
      rd_data; // 讀出資料 FIFO：每拍輸出 COLS 筆形成「一列」

  // Row-range Write channel
  sc_core::sc_fifo_in<MemRowWriteReq<T>>
      wr_req_rows;                // 寫請求 FIFO：包含起始 row 與連續 rows 數
  sc_core::sc_fifo_in<T> wr_data; // 待寫入資料 FIFO：依序提供每列的 COLS 筆
  sc_core::sc_fifo_out<bool> wr_done; // 每筆寫完的 ack

  SC_HAS_PROCESS(DRAM);

  // 建構：
  // nm : SystemC 模組名稱
  // csv_path : 後援檔案路徑（若不存在會自動建立並初始化為固定格式的 0）
  // rows : DRAM 總列數
  // cols : 每列欄位數
  DRAM(sc_core::sc_module_name nm, const std::string &csv_path,
       std::size_t rows, std::size_t cols);

  ~DRAM();

  // （可選）把目前 DRAM 狀態輸出成文字檔（debug 用）
  bool dump_to_text(const std::string &path);

private:
  // ===== 固定版式參數（使用 Params.h）=====
  static constexpr int WIDTH = CBI::DRAM::FIELD_WIDTH;
  static constexpr int PREC = CBI::DRAM::PRECISION;
  static constexpr char COMMA = CBI::DRAM::COMMA;
  static constexpr char NL = CBI::DRAM::NEWLINE;

  // ===== 模型行為參數 =====
  unsigned rd_bw_;           // 預留的讀取頻寬參數（目前未使用，保留以後擴充）
  unsigned wr_bw_;           // 預留的寫入頻寬參數（目前未使用，保留以後擴充）
  unsigned overhead_cycles_; // 每筆操作前固定延遲（cycle）
  std::size_t rows_;         // DRAM 列數
  std::size_t cols_;         // DRAM 欄數
  std::string path_;         // 後援檔案路徑（CSV/固定寬度文字）

  // 檔案與互斥（避免 read/write thread 交錯破壞檔案指標）
  std::fstream file_;
  std::mutex io_mtx_;

  // ===== 位移與長度計算（依固定版式 O(1) 定位）=====
  inline std::size_t row_len_() const {
    // 每列 = cols_ * WIDTH + (cols_-1) 個逗號 + '\n'
    return cols_ * WIDTH + (cols_ - 1) + 1;
  }
  inline std::size_t field_pos_in_row_(std::size_t c) const {
    // 第 c 欄的起始偏移：每欄位由 WIDTH 字元 + 1
    // 個逗號組成（最後一欄無逗號，但公式兼容）
    // |<--WIDTH-->|,|<--WIDTH-->|, ... |<--WIDTH-->|\n
    return c * (WIDTH + 1);
  }
  inline std::uint64_t row_offset_(std::size_t r) const {
    // 第 r 列在整個檔案中的起始位移
    return static_cast<std::uint64_t>(r) *
           static_cast<std::uint64_t>(row_len_());
  }
  inline std::uint64_t field_offset_(std::size_t r, std::size_t c) const {
    // (r,c) 欄位的檔案位移 = 列起始位移 + 欄位在列內的位移
    return row_offset_(r) + field_pos_in_row_(c);
  }
  inline std::uint64_t expected_file_size_() const {
    // 預期檔案總長度（rows_ 列 * 每列長度）
    return static_cast<std::uint64_t>(rows_) *
           static_cast<std::uint64_t>(row_len_());
  }

  // 需上鎖的版本：取得目前檔案大小
  std::uint64_t file_size_();
  // 假設外層已經拿到鎖：無鎖版本（供內部短期使用）
  std::uint64_t file_size_nolock_();

  // 初始化新檔：依固定格式寫入 ROWS 列，每列 COLS 個 0 值
  bool init_zero_file_(std::ofstream &out);

  // 將第 r 列讀入 buf（buf 長度需為 COLS）
  bool read_row_into_(std::size_t r, std::vector<T> &buf);

  // 把 buf（COLS 個元素）格式化為完整一列並寫回第 r 列
  bool write_row_from_(std::size_t r, const std::vector<T> &buf);

  // ===== Read path：整列區間 =====
  void read_process();

  // ===== Write path：整列區間 =====
  void write_process();
};

#endif // DRAM_H