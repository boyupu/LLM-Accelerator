#include "DMA.h"


// Constructor
template <typename T>
DMA_Controller<T>::DMA_Controller(
    sc_core::sc_module_name name,
    const std::vector<sc_core::sc_vector<sc_core::sc_signal<T>> *> &buffers,
    const std::vector<std::vector<T> *> &shadow_buffers,
    int rbw, int wbw, int overhead_, int dram_cols)
    : sc_core::sc_module(name), bufs_(buffers), shadow_bufs_(shadow_buffers),
      rbw_(rbw), wbw_(wbw), overhead_(overhead_), dram_cols_(dram_cols) {
  SC_THREAD(run);
}

// run() implementation
template <typename T>
void DMA_Controller<T>::run() {
  dma_busy.write(false);
  dma_done.write(false);

  while (true) {
    wait(clk.posedge_event());
    dma_done.write(false);

    if (!dma_start.read()) {
      continue;
    }

    if (bufs_.empty()) {
      DMA_REPORT_ERROR("DMA bufs_ is empty (no buffers registered)"
                       << " s=" << src_sel.read().to_uint()
                       << " d=" << dst_sel.read().to_uint()
                       << " src_idx=" << src_idx.read()
                       << " dst_idx=" << dst_idx.read() << " L=" << length.read());
    }

    if (shadow_bufs_.size() != bufs_.size()) {
      DMA_REPORT_ERROR("DMA: shadow_bufs_ size mismatch with bufs_");
    }

    dma_busy.write(true);

    const unsigned s = src_sel.read().to_uint();
    const unsigned d = dst_sel.read().to_uint();
    const int s_row = src_idx.read();
    const int d_row = dst_idx.read();
    const int L = length.read();

    // Case A: DRAM -> Buffer (length = rows)
    if (s == SEL_MEM && d < bufs_.size()) {
      DMA_REPORT_INFO("DMA Case: MEM->BUF"
                      << " s=" << s << " d=" << d << " src_row=" << s_row
                      << " dst_idx=" << dst_idx.read() << " rows(L)=" << L);

      if (L <= 0 || s_row < 0) {
        DMA_REPORT_ERROR("DMA MEM->BUF: invalid rows or src_row"
                         << " rows(L)=" << L << " src_row=" << s_row << " d="
                         << d << " di=" << dst_idx.read());
        dma_busy.write(false);
        dma_done.write(true);
        wait(clk.posedge_event());
        dma_done.write(false);
        continue;
      }

      auto *dst_buf = bufs_[d];
      const std::size_t dst_size = dst_buf->size();

      auto *dst_shadow = shadow_bufs_[d];
      if (!dst_shadow) {
        DMA_REPORT_ERROR("DMA MEM->BUF: dst_shadow is nullptr");
        dma_busy.write(false);
        dma_done.write(true);
        wait(clk.posedge_event());
        dma_done.write(false);
        continue;
      }

      const int di = dst_idx.read();

      if (di < 0) {
        DMA_REPORT_ERROR("DMA MEM->BUF: invalid dst_idx"
                         << " di=" << di << " d=" << d
                         << " dst_size=" << dst_size);
        dma_busy.write(false);
        dma_done.write(true);
        wait(clk.posedge_event());
        dma_done.write(false);
        continue;
      }

      std::uint32_t rows_clip = 0;
      if (di >= 0 && static_cast<std::size_t>(di) < dst_size) {
        const std::uint64_t room = dst_size - static_cast<std::size_t>(di);
        rows_clip = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            static_cast<std::uint64_t>(L), room / dram_cols_));
      }

      if (rows_clip < static_cast<std::uint32_t>(L)) {
        DMA_REPORT_ERROR("DMA MEM->BUF: rows clipped"
                         << " from=" << L << " to=" << rows_clip
                         << " di=" << di << " dst_size=" << dst_size
                         << " dram_cols_=" << dram_cols_);
      }

      if (rows_clip == 0) {
        DMA_REPORT_ERROR("DMA MEM->BUF: no room to write; skip"
                         << " d=" << d << " di=" << di
                         << " dst_size=" << dst_size << " L=" << L);
        dma_busy.write(false);
        dma_done.write(true);
        wait(clk.posedge_event());
        dma_done.write(false);
        continue;
      }

      MemRowReadReq<T> req{static_cast<std::uint32_t>(s_row), rows_clip};
      mem_rd_req_rows.write(req);

      const std::uint64_t to_read =
          static_cast<std::uint64_t>(rows_clip) * dram_cols_;

      std::vector<T> staging;
      staging.reserve(static_cast<std::size_t>(to_read));
      for (std::uint64_t n = 0; n < to_read; ++n) {
        staging.push_back(mem_rd_data.read());
      }

      const int write_latency = static_cast<int>((to_read + wbw_ - 1) / wbw_);
      const int total_latency = overhead_ + write_latency - rows_clip;
      for (int t = 0; t < total_latency; ++t)
        wait(clk.posedge_event());

      if (dst_shadow->size() < dst_size) {
        DMA_REPORT_ERROR("DMA MEM->BUF: dst_shadow size < dst_size");
      }

      for (std::uint64_t n = 0; n < to_read; ++n) {
        (*dst_shadow)[static_cast<std::size_t>(di) +
                      static_cast<std::size_t>(n)] =
            staging[static_cast<std::size_t>(n)];
      }

      dma_busy.write(false);
      dma_done.write(true);
      wait(clk.posedge_event());
      dma_done.write(false);
      continue;
    }

    // Case B: Buffer -> Buffer (length = elements)
    if (s < bufs_.size() && d < bufs_.size() && s != d) {
      DMA_REPORT_INFO("DMA Case: BUF->BUF"
                      << " s=" << s << " d=" << d << " si=" << src_idx.read()
                      << " di=" << dst_idx.read() << " N(L)=" << L);

      const int si = src_idx.read();
      const int di = dst_idx.read();
      const int N = L;

      bool ok = true;
      if (N <= 0 || si < 0 || di < 0) {
        ok = false;
      } else {
        const std::size_t ssz = bufs_[s]->size();
        const std::size_t dsz = bufs_[d]->size();
        if (static_cast<std::size_t>(si) >= ssz ||
            static_cast<std::size_t>(di) >= dsz ||
            static_cast<std::size_t>(si + N) > ssz ||
            static_cast<std::size_t>(di + N) > dsz) {
          ok = false;
        }
      }

      if (!ok) {
        DMA_REPORT_ERROR("DMA BUF->BUF: invalid arguments; skip"
                         << " s=" << s << " d=" << d << " si=" << si
                         << " di=" << di << " N=" << N
                         << " ssz=" << (bufs_[s]->size())
                         << " dsz=" << (bufs_[d]->size()));
        for (int i = 0; i < overhead_; ++i)
          wait(clk.posedge_event());
        dma_busy.write(false);
        dma_done.write(true);
        wait(clk.posedge_event());
        dma_done.write(false);
        continue;
      }

      auto *src_buf = bufs_[s];
      auto *dst_shadow = shadow_bufs_[d];
      if (!dst_shadow) {
        DMA_REPORT_ERROR("DMA BUF->BUF: dst_shadow is nullptr");
        dma_busy.write(false);
        dma_done.write(true);
        wait(clk.posedge_event());
        dma_done.write(false);
        continue;
      }

      const int read_latency =
          static_cast<int>((static_cast<long long>(N) + rbw_ - 1) / rbw_);
      const int total_latency = overhead_ + read_latency;
      for (int t = 0; t < total_latency; ++t)
        wait(clk.posedge_event());

      for (int i = 0; i < N; ++i) {
        T v = (*src_buf)[si + i].read();
        (*dst_shadow)[di + i] = v;
      }

      dma_busy.write(false);
      dma_done.write(true);
      wait(clk.posedge_event());
      dma_done.write(false);
      continue;
    }

    // Case C: Buffer -> DRAM (length = rows)
    if (s < bufs_.size() && d == SEL_MEM) {
      DMA_REPORT_INFO("DMA Case: BUF->MEM"
                      << " s=" << s << " d=" << d << " si=" << src_idx.read()
                      << " dst_row=" << d_row << " rows(L)=" << L);

      auto *src_buf = bufs_[s];
      const std::size_t ssz = src_buf->size();
      const int rows = L;

      if (rows <= 0 || d_row < 0) {
        DMA_REPORT_ERROR("DMA BUF->MEM: invalid rows or dst_row"
                         << " rows(L)=" << rows << " dst_row=" << d_row
                         << " s=" << s << " si=" << src_idx.read());
        dma_busy.write(false);
        dma_done.write(true);
        wait(clk.posedge_event());
        dma_done.write(false);
        continue;
      }

      const int si = src_idx.read();

      if (si < 0) {
        DMA_REPORT_ERROR("DMA BUF->MEM: invalid src_idx"
                         << " si=" << si << " s=" << s << " ssz=" << ssz);
        dma_busy.write(false);
        dma_done.write(true);
        wait(clk.posedge_event());
        dma_done.write(false);
        continue;
      }

      const std::uint64_t need = static_cast<std::uint64_t>(rows) * dram_cols_;

      std::uint64_t avail = 0;
      if (si >= 0 && static_cast<std::size_t>(si) < ssz) {
        avail = ssz - static_cast<std::size_t>(si);
      }
      if (need > avail) {
        DMA_REPORT_ERROR("DMA BUF->MEM: not enough source data; rows clipped"
                         << " si=" << si << " ssz=" << ssz << " need=" << need
                         << " avail=" << avail << " rows=" << rows);
      }

      const std::uint32_t rows_clip =
          static_cast<std::uint32_t>(std::min<std::uint64_t>(
              static_cast<std::uint64_t>(rows), avail / dram_cols_));

      const std::uint64_t to_send =
          static_cast<std::uint64_t>(rows_clip) * dram_cols_;

      std::vector<T> staging;
      staging.reserve(static_cast<std::size_t>(to_send));
      for (std::uint64_t n = 0; n < to_send; ++n) {
        staging.push_back((*src_buf)[static_cast<std::size_t>(si) +
                                     static_cast<std::size_t>(n)]
                              .read());
      }

      MemRowWriteReq<T> req{static_cast<std::uint32_t>(d_row), rows_clip};
      mem_wr_req_rows.write(req);

      const int read_latency =
          static_cast<int>((static_cast<long long>(to_send) + rbw_ - 1) / rbw_);
      const int total_latency = overhead_ + read_latency - rows_clip;
      for (int t = 0; t < total_latency; ++t)
        wait(clk.posedge_event());

      for (std::uint64_t n = 0; n < to_send; ++n) {
        mem_wr_data.write(staging[static_cast<std::size_t>(n)]);
      }

      (void)mem_wr_done.read();

      if (rows_clip < static_cast<std::uint32_t>(rows)) {
        DMA_REPORT_ERROR("DMA BUF->MEM: rows clipped"
                         << " from=" << rows << " to=" << rows_clip
                         << " si=" << si << " ssz=" << ssz
                         << " dram_cols_=" << dram_cols_);
      }

      dma_busy.write(false);
      dma_done.write(true);
      wait(clk.posedge_event());
      dma_done.write(false);
      continue;
    }

    // Unsupported combination
    DMA_REPORT_ERROR("DMA: unsupported src/dst combination"
                     << " s=" << s << " d=" << d
                     << " src_idx=" << src_idx.read()
                     << " dst_idx=" << dst_idx.read() << " L=" << L);
    for (int i = 0; i < overhead_; ++i)
      wait(clk.posedge_event());
    dma_busy.write(false);
    dma_done.write(true);
    wait(clk.posedge_event());
    dma_done.write(false);
  }
}

// Explicit template instantiation
template class DMA_Controller<sc_dt::sc_int<16>>;
