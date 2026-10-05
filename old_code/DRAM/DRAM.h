#ifndef DRAM_H
#define DRAM_H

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

#include <mem_types.h>
#include <sysc/utils/sc_report.h>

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
 *   # 產生 build + compile_commands.json
 *   cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
 *   cmake --build build -j
 *   ./build/test_array
 */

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
template <typename T, std::size_t ROWS, std::size_t COLS>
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
  DRAM(sc_core::sc_module_name nm, const std::string &csv_path)
      : sc_module(nm), rd_bw_(1), wr_bw_(1), overhead_cycles_(5),
        path_(csv_path) {
    if (path_.empty()) {
      // 若未提供路徑，視為嚴重錯誤（SC_REPORT_ERROR 會終止模擬或回報）
      SC_REPORT_ERROR(name(),
                      "File-backed DRAM requires a non-empty file path");
    }

    // 以 in/out 開啟；binary 模式避免行尾轉換
    file_.open(path_.c_str(), std::ios::in | std::ios::out | std::ios::binary);

    if (!file_.is_open()) {
      // 若檔案不存在，建立並初始化為 0（固定寬度格式）
      std::ofstream init(path_.c_str(), std::ios::out | std::ios::binary);
      if (!init.is_open()) {
        SC_REPORT_ERROR(name(), "Cannot create DRAM backing file");
      }
      if (!init_zero_file_(init)) {
        SC_REPORT_ERROR(name(), "Failed to initialize DRAM file with zeros");
      }
      init.close();

      // 再次以 in/out 開啟，供後續讀寫使用
      file_.open(path_.c_str(),
                 std::ios::in | std::ios::out | std::ios::binary);
      if (!file_.is_open()) {
        SC_REPORT_ERROR(name(), "Cannot reopen DRAM backing file after init");
      }
    } else {
      // 檢查現有檔案大小是否符合預期（固定列長 * ROWS）
      const auto want = expected_file_size_();
      auto sz = file_size_();

      // 容許微小誤差：若只差 1 byte 且尾端不是 '\n'，自動補一個 LF
      if (sz + 1 == want) {
        std::lock_guard<std::mutex> lk(io_mtx_);
        file_.seekp(0, std::ios::end);
        file_.write("\n", 1);
        file_.flush();
        sz = file_size_nolock_(); // 內部不再重入上鎖
      }

      if (sz != want) {
        std::ostringstream oss;
        oss << "Backing file size mismatch. Got " << sz << " bytes, expected "
            << want
            << ". Please normalize CSV to fixed-width format "
               "(WIDTH="
            << WIDTH << ", PREC=" << PREC << ", LF line endings).";
        SC_REPORT_ERROR(name(), oss.str().c_str());
      }
    }

    // SystemC threads
    SC_THREAD(read_process);
    sensitive << clk.pos(); // 一拍一列輸出
    dont_initialize();

    SC_THREAD(write_process);
    sensitive << clk.pos(); // 一拍一列寫入
    dont_initialize();

    dram_rd_busy.initialize(false);
    dram_wr_busy.initialize(false);
  }

  ~DRAM() {
    std::lock_guard<std::mutex> lk(io_mtx_);
    if (file_.is_open())
      file_.close();
  }

  // （可選）把目前 DRAM 狀態輸出成文字檔（debug 用）
  bool dump_to_text(const std::string &path) {
    std::ofstream out(path);
    if (!out.is_open())
      return false;

    out.setf(std::ios::fixed, std::ios::floatfield);
    out << std::showpos << std::setprecision(PREC);

    std::vector<T> buf(COLS);
    for (std::size_t r = 0; r < ROWS; ++r) {
      if (!read_row_into_(r, buf)) {
        std::ostringstream e;
        e << "Failed to read row from backing file (r=" << r << ")";
        SC_REPORT_ERROR(name(), e.str().c_str());
        return false;
      }
      for (std::size_t c = 0; c < COLS; ++c) {
        out << std::setw(WIDTH) << buf[c];
        if (c + 1 < COLS)
          out << COMMA;
      }
      out << NL;
    }
    return true;
  }

private:
  // ===== 固定版式參數（可依需求調整）=====
  static constexpr int WIDTH =
      15; // 每個數值欄位固定寬度（包含符號、小數點與數字）
  static constexpr int PREC = 8; // 小數位數（I/O 皆以固定小數位輸出）
  static constexpr char COMMA = ',';
  static constexpr char NL = '\n';

  // ===== 模型行為參數 =====
  unsigned rd_bw_;           // 預留的讀取頻寬參數（目前未使用，保留以後擴充）
  unsigned wr_bw_;           // 預留的寫入頻寬參數（目前未使用，保留以後擴充）
  unsigned overhead_cycles_; // 每筆操作前固定延遲（cycle）
  std::string path_;         // 後援檔案路徑（CSV/固定寬度文字）

  // 檔案與互斥（避免 read/write thread 交錯破壞檔案指標）
  std::fstream file_;
  std::mutex io_mtx_;

  // ===== 位移與長度計算（依固定版式 O(1) 定位）=====
  static inline std::size_t row_len_() {
    // 每列 = COLS * WIDTH + (COLS-1) 個逗號 + '\n'
    return COLS * WIDTH + (COLS - 1) + 1;
  }
  static inline std::size_t field_pos_in_row_(std::size_t c) {
    // 第 c 欄的起始偏移：每欄位由 WIDTH 字元 + 1
    // 個逗號組成（最後一欄無逗號，但公式兼容）
    // |<--WIDTH-->|,|<--WIDTH-->|, ... |<--WIDTH-->|\n
    return c * (WIDTH + 1);
  }
  static inline std::uint64_t row_offset_(std::size_t r) {
    // 第 r 列在整個檔案中的起始位移
    return static_cast<std::uint64_t>(r) *
           static_cast<std::uint64_t>(row_len_());
  }
  static inline std::uint64_t field_offset_(std::size_t r, std::size_t c) {
    // (r,c) 欄位的檔案位移 = 列起始位移 + 欄位在列內的位移
    return row_offset_(r) + field_pos_in_row_(c);
  }
  static inline std::uint64_t expected_file_size_() {
    // 預期檔案總長度（ROWS 列 * 每列長度）
    return static_cast<std::uint64_t>(ROWS) *
           static_cast<std::uint64_t>(row_len_());
  }

  // 需上鎖的版本：取得目前檔案大小
  std::uint64_t file_size_() {
    std::lock_guard<std::mutex> lk(io_mtx_);
    file_.seekg(0, std::ios::end);
    return static_cast<std::uint64_t>(file_.tellg());
  }
  // 假設外層已經拿到鎖：無鎖版本（供內部短期使用）
  std::uint64_t file_size_nolock_() {
    file_.seekg(0, std::ios::end);
    return static_cast<std::uint64_t>(file_.tellg());
  }

  // 初始化新檔：依固定格式寫入 ROWS 列，每列 COLS 個 0 值
  bool init_zero_file_(std::ofstream &out) {
    out.setf(std::ios::fixed, std::ios::floatfield);
    out << std::showpos << std::setprecision(PREC);

    std::string line;
    line.reserve(row_len_());

    for (std::size_t r = 0; r < ROWS; ++r) {
      std::ostringstream oss;
      oss.setf(std::ios::fixed, std::ios::floatfield);
      oss << std::showpos << std::setprecision(PREC);

      for (std::size_t c = 0; c < COLS; ++c) {
        oss << std::setw(WIDTH) << static_cast<T>(0);
        if (c + 1 < COLS)
          oss << COMMA;
      }
      oss << NL;

      line = oss.str();
      if (line.size() != row_len_())
        return false; // 安全檢查：格式長度必須與理論長度一致
      out.write(line.data(), static_cast<std::streamsize>(line.size()));
      if (!out)
        return false;
    }
    return true;
  }

  // 將第 r 列讀入 buf（buf 長度需為 COLS）
  bool read_row_into_(std::size_t r, std::vector<T> &buf) {
    if (r >= ROWS)
      return false; // 越界保護

    std::string row;
    row.resize(row_len_()); // 預先配置固定列長

    {
      // 進入臨界區：避免與寫入執行緒同時操作檔案指標
      std::lock_guard<std::mutex> lk(io_mtx_);
      file_.seekg(static_cast<std::streamoff>(row_offset_(r)), std::ios::beg);
      file_.read(&row[0], static_cast<std::streamsize>(row_len_()));
      if (!file_)
        return false;
    }

    // 逐欄解析：以固定寬度切出字串欄位並使用 std::stod 轉成 double，再 cast 為
    // T
    for (std::size_t c = 0; c < COLS; ++c) {
      const std::size_t pos = field_pos_in_row_(c);
      const std::string field = row.substr(pos, WIDTH);
      double x = 0.0;
      try {
        x = std::stod(field);
      } catch (...) {
        std::ostringstream w;
        w << "Bad numeric field while reading; using 0"
          << " (r=" << r << ", c=" << c << ", field=\"" << field << "\")";
        // 若欄位不是合法數字，回報警告並以 0 代替（提高健壯性）
        SC_REPORT_ERROR(name(), w.str().c_str());
        x = 0.0;
      }
      buf[c] = static_cast<T>(x);
    }
    return true;
  }

  // 把 buf（COLS 個元素）格式化為完整一列並寫回第 r 列
  bool write_row_from_(std::size_t r, const std::vector<T> &buf) {
    if (r >= ROWS)
      return false; // 越界保護

    std::ostringstream oss;
    oss.setf(std::ios::fixed, std::ios::floatfield);
    oss << std::showpos << std::setprecision(PREC);

    for (std::size_t c = 0; c < COLS; ++c) {
      oss << std::setw(WIDTH) << buf[c];
      if (c + 1 < COLS)
        oss << COMMA;
    }
    oss << NL;

    std::string line = oss.str();
    if (line.size() != row_len_()) {
      // === 這裡加 debug，把該 row 的所有數字印出來 ===
      std::ostringstream dbg;
      dbg.setf(std::ios::fixed, std::ios::floatfield);
      dbg << "Formatted row length mismatch at row r=" << r
          << ", line.size=" << line.size() << ", expected=" << row_len_()
          << "\n";

      dbg << "Row values:";
      for (std::size_t c = 0; c < COLS; ++c) {
        dbg << " [" << c << "]=" << buf[c];
      }

      SC_REPORT_ERROR(name(), dbg.str().c_str());
      return false;
    }

    {
      // 進入臨界區：定位到第 r 列開頭，整列覆寫並 flush 落盤
      std::lock_guard<std::mutex> lk(io_mtx_);
      file_.seekp(static_cast<std::streamoff>(row_offset_(r)), std::ios::beg);
      file_.write(line.data(), static_cast<std::streamsize>(line.size()));
      file_.flush(); // 確保落盤（避免系統快取造成讀回舊值）
      if (!file_)
        return false;
    }
    return true;
  }

  // ===== Read path：整列區間 =====
  void read_process() {
    std::vector<T> row_buf(COLS); // 暫存單列資料的緩衝

    while (true) {
      auto req = rd_req_rows.read(); // 取得一筆 row-range 讀請求
      std::uint32_t row = req.row;   // 起始列索引
      std::uint32_t rows = req.rows; // 連續列數

      if (rows == 0 || row >= ROWS) {
        std::ostringstream w;
        w << "row-read out of range or zero-sized; drop: "
          << "row=" << row << ", rows=" << rows << ", ROWS=" << ROWS;
        SC_REPORT_ERROR(name(), w.str().c_str());
        continue;
      }

      std::uint32_t rows_clip = rows; // 可能被裁切的有效列數
      if (row + rows > ROWS) {
        // 若超過邊界，裁切到合法範圍並給警告（仍服務合法範圍）
        rows_clip = static_cast<std::uint32_t>(ROWS - row);
        std::ostringstream w;
        w << "row-read clipped due to range overflow: "
          << "row=" << row << ", rows=" << rows << ", ROWS=" << ROWS
          << ", rows_clip=" << rows_clip;
        SC_REPORT_ERROR(name(), w.str().c_str());
      }
      dram_rd_busy.write(true);
      // 固定延遲（整筆請求前置延遲，模擬 DRAM/控制器啟動成本）
      for (unsigned i = 0; i < overhead_cycles_; ++i)
        wait();

      const std::size_t real_latency = static_cast<std::size_t>(
          std::ceil(static_cast<double>(rows_clip) / 0.95));

      for (std::size_t i = 0; i < real_latency; ++i)
        wait();

      // 逐列讀出；一列一拍（每拍透過 rd_data 送出 COLS 筆資料）
      for (std::uint32_t rr = 0; rr < rows_clip; ++rr) {
        const std::size_t r = static_cast<std::size_t>(row + rr);
        if (!read_row_into_(r, row_buf)) {
          std::ostringstream e;
          e << "Failed to read row from backing file (r=" << r << ")";
          SC_REPORT_ERROR(name(), e.str().c_str());
        }
        for (std::size_t cc = 0; cc < COLS; ++cc) {
          rd_data.write(row_buf[cc]); // 依序把一整列的 COLS 值寫進輸出 FIFO
        }
        // wait(); // 一列完成佔用一個時脈週期
      }
      dram_rd_busy.write(false); // 讀請求服務完成
    }
  }

  // ===== Write path：整列區間 =====
  void write_process() {
    std::vector<T> row_buf(COLS); // 暫存單列欲寫入資料

    while (true) {
      auto req = wr_req_rows.read(); // 取得一筆 row-range 寫請求
      std::uint32_t row = req.row;   // 起始列索引
      std::uint32_t rows = req.rows; // 連續列數

      if (rows == 0 || row >= ROWS) {
        std::ostringstream w;
        w << "row-write out of range or zero-sized; drop: "
          << "row=" << row << ", rows=" << rows << ", ROWS=" << ROWS;
        SC_REPORT_ERROR(name(), w.str().c_str());
        // 無效請求：仍需把 wr_data 中對應資料讀掉，避免上下游堵塞
        for (std::uint32_t rr = 0; rr < rows; ++rr) {
          for (std::size_t cc = 0; cc < COLS; ++cc) {
            (void)wr_data.read(); // 丟棄
          }
        }
        wr_done.write(false); // 告知該請求未被實際寫入
        continue;
      }

      std::uint32_t rows_clip = rows; // 合法列數（可能被裁切）
      bool clipped = false;
      if (row + rows > ROWS) {
        rows_clip = static_cast<std::uint32_t>(ROWS - row);
        clipped = true;
        std::ostringstream w;
        w << "row-write clipped due to range overflow: "
          << "row=" << row << ", rows=" << rows << ", ROWS=" << ROWS
          << ", rows_clip=" << rows_clip;
        SC_REPORT_ERROR(name(), w.str().c_str());
      }
      dram_wr_busy.write(true);
      // 固定延遲（整筆請求前置延遲）
      for (unsigned i = 0; i < overhead_cycles_; ++i)
        wait();

      const std::size_t real_latency = static_cast<std::size_t>(
          std::ceil(static_cast<double>(rows_clip) / 0.95));

      for (std::size_t i = 0; i < real_latency; ++i)
        wait();

      // 先寫合法部分：每列消耗 COLS 筆輸入並寫回檔案，一列一拍
      for (std::uint32_t rr = 0; rr < rows_clip; ++rr) {
        for (std::size_t cc = 0; cc < COLS; ++cc) {
          row_buf[cc] = wr_data.read(); // 若上游沒供資料會阻塞等待
        }
        const std::size_t r = static_cast<std::size_t>(row + rr);
        if (!write_row_from_(r, row_buf)) {
          std::ostringstream e;
          e << "Failed to write row to backing file (r=" << r << ")";
          SC_REPORT_ERROR(name(), e.str().c_str());
        }
        // wait(); // 一列寫入佔用一個時脈週期
      }

      // 若請求超出邊界，被裁切的後半部仍需把資料讀掉（避免上游阻塞）
      for (std::uint32_t rr = rows_clip; rr < rows; ++rr) {
        for (std::size_t cc = 0; cc < COLS; ++cc) {
          (void)wr_data.read(); // 丟棄
        }
      }
      dram_wr_busy.write(false);
      wr_done.write(true); // 發出完成訊號（對應這一筆寫請求）
    }
  }
};

#endif // DRAM_H