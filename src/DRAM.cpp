#include "DRAM.h"
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <vector>

// Constructor
template <typename T>
DRAM<T>::DRAM(sc_core::sc_module_name nm, const std::string &csv_path,
              std::size_t rows, std::size_t cols)
    : sc_module(nm), rd_bw_(1), wr_bw_(1), overhead_cycles_(5),
      rows_(rows), cols_(cols), path_(csv_path) {
  if (path_.empty()) {
    SC_REPORT_ERROR(name(), "File-backed DRAM requires a non-empty file path");
  }

  file_.open(path_.c_str(), std::ios::in | std::ios::out | std::ios::binary);

  if (!file_.is_open()) {
    std::ofstream init(path_.c_str(), std::ios::out | std::ios::binary);
    if (!init.is_open()) {
      SC_REPORT_ERROR(name(), "Cannot create DRAM backing file");
    }
    if (!init_zero_file_(init)) {
      SC_REPORT_ERROR(name(), "Failed to initialize DRAM file with zeros");
    }
    init.close();

    file_.open(path_.c_str(), std::ios::in | std::ios::out | std::ios::binary);
    if (!file_.is_open()) {
      SC_REPORT_ERROR(name(), "Cannot reopen DRAM backing file after init");
    }
  } else {
    const auto want = expected_file_size_();
    auto sz = file_size_();

    if (sz + 1 == want) {
      std::lock_guard<std::mutex> lk(io_mtx_);
      file_.seekp(0, std::ios::end);
      file_.write("\n", 1);
      file_.flush();
      sz = file_size_nolock_();
    }

    if (sz != want) {
      std::ostringstream oss;
      oss << "Backing file size mismatch. Got " << sz << " bytes, expected "
          << want
          << ". Please normalize CSV to fixed-width format "
             "(WIDTH=" << WIDTH << ", PREC=" << PREC << ", LF line endings).";
      SC_REPORT_ERROR(name(), oss.str().c_str());
    }
  }

  SC_THREAD(read_process);
  sensitive << clk.pos();
  dont_initialize();

  SC_THREAD(write_process);
  sensitive << clk.pos();
  dont_initialize();

  dram_rd_busy.initialize(false);
  dram_wr_busy.initialize(false);
}

// Destructor
template <typename T>
DRAM<T>::~DRAM() {
  std::lock_guard<std::mutex> lk(io_mtx_);
  if (file_.is_open())
    file_.close();
}

// dump_to_text
template <typename T>
bool DRAM<T>::dump_to_text(const std::string &path) {
  std::ofstream out(path);
  if (!out.is_open())
    return false;

  out.setf(std::ios::fixed, std::ios::floatfield);
  out << std::showpos << std::setprecision(PREC);

  std::vector<T> buf(cols_);
  for (std::size_t r = 0; r < rows_; ++r) {
    if (!read_row_into_(r, buf)) {
      std::ostringstream e;
      e << "Failed to read row from backing file (r=" << r << ")";
      SC_REPORT_ERROR(name(), e.str().c_str());
      return false;
    }
    for (std::size_t c = 0; c < cols_; ++c) {
      out << std::setw(WIDTH) << buf[c];
      if (c + 1 < cols_)
        out << COMMA;
    }
    out << NL;
  }
  return true;
}

// file_size_
template <typename T>
std::uint64_t DRAM<T>::file_size_() {
  std::lock_guard<std::mutex> lk(io_mtx_);
  file_.seekg(0, std::ios::end);
  return static_cast<std::uint64_t>(file_.tellg());
}

// file_size_nolock_
template <typename T>
std::uint64_t DRAM<T>::file_size_nolock_() {
  file_.seekg(0, std::ios::end);
  return static_cast<std::uint64_t>(file_.tellg());
}

// init_zero_file_
template <typename T>
bool DRAM<T>::init_zero_file_(std::ofstream &out) {
  out.setf(std::ios::fixed, std::ios::floatfield);
  out << std::showpos << std::setprecision(PREC);

  std::string line;
  line.reserve(row_len_());

  for (std::size_t r = 0; r < rows_; ++r) {
    std::ostringstream oss;
    oss.setf(std::ios::fixed, std::ios::floatfield);
    oss << std::showpos << std::setprecision(PREC);

    for (std::size_t c = 0; c < cols_; ++c) {
      oss << std::setw(WIDTH) << static_cast<T>(0);
      if (c + 1 < cols_)
        oss << COMMA;
    }
    oss << NL;

    line = oss.str();
    if (line.size() != row_len_())
      return false;
    out.write(line.data(), static_cast<std::streamsize>(line.size()));
    if (!out)
      return false;
  }
  return true;
}

// read_row_into_
template <typename T>
bool DRAM<T>::read_row_into_(std::size_t r, std::vector<T> &buf) {
  if (r >= rows_)
    return false;

  std::string row;
  row.resize(row_len_());

  {
    std::lock_guard<std::mutex> lk(io_mtx_);
    file_.seekg(static_cast<std::streamoff>(row_offset_(r)), std::ios::beg);
    file_.read(&row[0], static_cast<std::streamsize>(row_len_()));
    if (!file_)
      return false;
  }

  for (std::size_t c = 0; c < cols_; ++c) {
    const std::size_t pos = field_pos_in_row_(c);
    const std::string field = row.substr(pos, WIDTH);
    double x = 0.0;
    try {
      x = std::stod(field);
    } catch (...) {
      std::ostringstream w;
      w << "Bad numeric field while reading; using 0"
        << " (r=" << r << ", c=" << c << ", field=\"" << field << "\")";
      SC_REPORT_ERROR(name(), w.str().c_str());
      x = 0.0;
    }
    buf[c] = static_cast<T>(x);
  }
  return true;
}

// write_row_from_
template <typename T>
bool DRAM<T>::write_row_from_(std::size_t r, const std::vector<T> &buf) {
  if (r >= rows_)
    return false;

  std::ostringstream oss;
  oss.setf(std::ios::fixed, std::ios::floatfield);
  oss << std::showpos << std::setprecision(PREC);

  for (std::size_t c = 0; c < cols_; ++c) {
    oss << std::setw(WIDTH) << buf[c];
    if (c + 1 < cols_)
      oss << COMMA;
  }
  oss << NL;

  std::string line = oss.str();
  if (line.size() != row_len_()) {
    std::ostringstream dbg;
    dbg.setf(std::ios::fixed, std::ios::floatfield);
    dbg << "Formatted row length mismatch at row r=" << r
        << ", line.size=" << line.size() << ", expected=" << row_len_()
        << "\n";

    dbg << "Row values:";
    for (std::size_t c = 0; c < cols_; ++c) {
      dbg << " [" << c << "]=" << buf[c];
    }

    SC_REPORT_ERROR(name(), dbg.str().c_str());
    return false;
  }

  {
    std::lock_guard<std::mutex> lk(io_mtx_);
    file_.seekp(static_cast<std::streamoff>(row_offset_(r)), std::ios::beg);
    file_.write(line.data(), static_cast<std::streamsize>(line.size()));
    file_.flush();
    if (!file_)
      return false;
  }
  return true;
}

// read_process
template <typename T>
void DRAM<T>::read_process() {
  std::vector<T> row_buf(cols_);

  while (true) {
    auto req = rd_req_rows.read();
    std::uint32_t row = req.row;
    std::uint32_t rows = req.rows;

    if (rows == 0 || row >= rows_) {
      std::ostringstream w;
      w << "row-read out of range or zero-sized; drop: "
        << "row=" << row << ", rows=" << rows << ", rows_=" << rows_;
      SC_REPORT_ERROR(name(), w.str().c_str());
      continue;
    }

    std::uint32_t rows_clip = rows;
    if (row + rows > rows_) {
      rows_clip = static_cast<std::uint32_t>(rows_ - row);
      std::ostringstream w;
      w << "row-read clipped due to range overflow: "
        << "row=" << row << ", rows=" << rows << ", rows_=" << rows_
        << ", rows_clip=" << rows_clip;
      SC_REPORT_ERROR(name(), w.str().c_str());
    }
    dram_rd_busy.write(true);

    for (unsigned i = 0; i < overhead_cycles_; ++i)
      wait();

    const std::size_t real_latency = static_cast<std::size_t>(
        std::ceil(static_cast<double>(rows_clip) / 0.95));

    for (std::size_t i = 0; i < real_latency; ++i)
      wait();

    for (std::uint32_t rr = 0; rr < rows_clip; ++rr) {
      const std::size_t r = static_cast<std::size_t>(row + rr);
      if (!read_row_into_(r, row_buf)) {
        std::ostringstream e;
        e << "Failed to read row from backing file (r=" << r << ")";
        SC_REPORT_ERROR(name(), e.str().c_str());
      }
      for (std::size_t cc = 0; cc < cols_; ++cc) {
        rd_data.write(row_buf[cc]);
      }
    }
    dram_rd_busy.write(false);
  }
}

// write_process
template <typename T>
void DRAM<T>::write_process() {
  std::vector<T> row_buf(cols_);

  while (true) {
    auto req = wr_req_rows.read();
    std::uint32_t row = req.row;
    std::uint32_t rows = req.rows;

    if (rows == 0 || row >= rows_) {
      std::ostringstream w;
      w << "row-write out of range or zero-sized; drop: "
        << "row=" << row << ", rows=" << rows << ", rows_=" << rows_;
      SC_REPORT_ERROR(name(), w.str().c_str());
      for (std::uint32_t rr = 0; rr < rows; ++rr) {
        for (std::size_t cc = 0; cc < cols_; ++cc) {
          (void)wr_data.read();
        }
      }
      wr_done.write(false);
      continue;
    }

    std::uint32_t rows_clip = rows;
    bool clipped = false;
    if (row + rows > rows_) {
      rows_clip = static_cast<std::uint32_t>(rows_ - row);
      clipped = true;
      std::ostringstream w;
      w << "row-write clipped due to range overflow: "
        << "row=" << row << ", rows=" << rows << ", rows_=" << rows_
        << ", rows_clip=" << rows_clip;
      SC_REPORT_ERROR(name(), w.str().c_str());
    }
    dram_wr_busy.write(true);

    for (unsigned i = 0; i < overhead_cycles_; ++i)
      wait();

    const std::size_t real_latency = static_cast<std::size_t>(
        std::ceil(static_cast<double>(rows_clip) / 0.95));

    for (std::size_t i = 0; i < real_latency; ++i)
      wait();

    for (std::uint32_t rr = 0; rr < rows_clip; ++rr) {
      for (std::size_t cc = 0; cc < cols_; ++cc) {
        row_buf[cc] = wr_data.read();
      }
      const std::size_t r = static_cast<std::size_t>(row + rr);
      if (!write_row_from_(r, row_buf)) {
        std::ostringstream e;
        e << "Failed to write row to backing file (r=" << r << ")";
        SC_REPORT_ERROR(name(), e.str().c_str());
      }
    }

    for (std::uint32_t rr = rows_clip; rr < rows; ++rr) {
      for (std::size_t cc = 0; cc < cols_; ++cc) {
        (void)wr_data.read();
      }
    }
    dram_wr_busy.write(false);
    wr_done.write(true);
  }
}

// Explicit template instantiation
template class DRAM<sc_dt::sc_int<16>>;
