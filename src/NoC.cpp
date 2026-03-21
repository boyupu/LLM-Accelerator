#include "NoC.h"

// ===========================================================================
//                          Constructor / Destructor
// ===========================================================================

template <typename T>
NoC<T>::NoC(sc_core::sc_module_name name, int lanes, int nx, int ny)
    : sc_core::sc_module(name),
      lanes_(lanes),
      nx_(nx),
      ny_(ny),
      num_nodes_(nx * ny),
      noc_busy("noc_busy") {
  // Allocate dynamic arrays
  noc_cmd_in  = new sc_core::sc_fifo_in<NocCmd<T>>[num_nodes_];
  noc_cmd_out = new sc_core::sc_fifo_out<NocCmd<T>>[num_nodes_];
  noc_data_in  = new sc_core::sc_fifo_in<T>[num_nodes_];
  noc_data_out = new sc_core::sc_fifo_out<T>[num_nodes_];

  SC_THREAD(run);
  sensitive << clk.pos();
  dont_initialize();
}

template <typename T>
NoC<T>::~NoC() {
  delete[] noc_cmd_in;
  delete[] noc_cmd_out;
  delete[] noc_data_in;
  delete[] noc_data_out;
}

// ===========================================================================
//                          Coordinate Utilities
// ===========================================================================

template <typename T>
int NoC<T>::coord_to_id(sc_dt::sc_uint<5> x, sc_dt::sc_uint<5> y) const {
  int xi = x.to_uint();
  int yi = y.to_uint();
  return yi * nx_ + xi;
}

template <typename T>
void NoC<T>::id_to_xy(int id, int& x, int& y) const {
  x = id % nx_;
  y = id / nx_;
}

template <typename T>
int NoC<T>::manhattan_dist_xy(sc_dt::sc_uint<5> sx, sc_dt::sc_uint<5> sy,
                              sc_dt::sc_uint<5> dx, sc_dt::sc_uint<5> dy) const {
  int sxi = sx.to_uint();
  int syi = sy.to_uint();
  int dxi = dx.to_uint();
  int dyi = dy.to_uint();
  return std::abs(sxi - dxi) + std::abs(syi - dyi);
}

// ===========================================================================
//                          Latency Calculations
// ===========================================================================

template <typename T>
int NoC<T>::hop_latency_cycles_unicast(const NocCmd<T>& cmd,
                                       sc_dt::sc_uint<5> dx,
                                       sc_dt::sc_uint<5> dy) const {
  return 3 * manhattan_dist_xy(cmd.src_x, cmd.src_y, dx, dy);
}

template <typename T>
int NoC<T>::hop_service_cycles(int len) const {
  const int L            = std::max(1, len);
  const int flit_cycles  = (L + lanes_ - 1) / lanes_;
  return 3 + flit_cycles;
}

// ===========================================================================
//                          XY Routing Path Builder
// ===========================================================================

template <typename T>
std::vector<typename NoC<T>::HopRef>
NoC<T>::build_xy_path(int src_id, int dst_id) const {
  std::vector<HopRef> path;

  int x, y, dx, dy;
  id_to_xy(src_id, x, y);
  id_to_xy(dst_id, dx, dy);

  int cur_id = src_id;

  // X-dimension routing first
  while (x != dx) {
    if (dx > x) {
      path.push_back(HopRef{cur_id, Dir::E});
      ++x;
    } else {
      path.push_back(HopRef{cur_id, Dir::W});
      --x;
    }
    cur_id = y * nx_ + x;
  }

  // Y-dimension routing second
  while (y != dy) {
    if (dy > y) {
      path.push_back(HopRef{cur_id, Dir::S});
      ++y;
    } else {
      path.push_back(HopRef{cur_id, Dir::N});
      --y;
    }
    cur_id = y * nx_ + x;
  }

  return path;
}

// ===========================================================================
//                          Congestion Estimation
// ===========================================================================

template <typename T>
long long NoC<T>::port_finish_time(const std::deque<OutEntry>& q,
                                   long long now) const {
  long long t = now;

  for (const auto& e : q) {
    const int rem = std::max(0, e.remaining);
    if (rem == 0) {
      continue;
    }
    long long start = std::max(t, e.ready_at);
    t = start + rem;
  }

  return t;
}

template <typename T>
int NoC<T>::estimate_and_reserve_congestion(OutQ& outq, long long now,
                                            int src_id, int dst_id,
                                            int len) const {
  (void)src_id;

  const auto path = build_xy_path(src_id, dst_id);
  if (path.empty()) {
    return 0;
  }

  const int svc      = hop_service_cycles(len);
  long long total_wait = 0;

  for (std::size_t hi = 0; hi < path.size(); ++hi) {
    const int r = path[hi].router_id;
    const int d = path[hi].dir;

    if (r < 0 || r >= num_nodes_ || d < 0 || d >= NUM_DIRS) {
      continue;
    }

    const long long arrival   = now + 3LL * static_cast<long long>(hi) + total_wait;
    const long long finish    = port_finish_time(outq[r][d], now);
    const long long start     = std::max(arrival, finish);
    const long long wait_here = start - arrival;

    total_wait += wait_here;

    if (outq[r][d].size() < static_cast<std::size_t>(OUTBUF_DEPTH)) {
      outq[r][d].push_back(OutEntry{arrival, svc});
    } else {
      outq[r][d].push_back(OutEntry{arrival, svc});
    }
  }

  if (total_wait < 0) {
    total_wait = 0;
  }
  if (total_wait > std::numeric_limits<int>::max()) {
    return std::numeric_limits<int>::max();
  }

  return total_wait;
}

template <typename T>
int NoC<T>::estimate_congestion_wait_only(const OutQ& outq, long long now,
                                          int src_id, int dst_id,
                                          int len) const {
  (void)len;

  const auto path = build_xy_path(src_id, dst_id);
  if (path.empty()) {
    return 0;
  }

  long long total_wait = 0;

  for (std::size_t hi = 0; hi < path.size(); ++hi) {
    const int r = path[hi].router_id;
    const int d = path[hi].dir;

    if (r < 0 || r >= num_nodes_ || d < 0 || d >= NUM_DIRS) {
      continue;
    }

    const long long arrival   = now + 3LL * static_cast<long long>(hi) + total_wait;
    const long long finish    = port_finish_time(outq[r][d], now);
    const long long start     = std::max(arrival, finish);
    const long long wait_here = start - arrival;

    total_wait += wait_here;
  }

  if (total_wait < 0) {
    total_wait = 0;
  }
  if (total_wait > std::numeric_limits<int>::max()) {
    return std::numeric_limits<int>::max();
  }

  return total_wait;
}

// ===========================================================================
//                          Multicast Congestion Reservation
// ===========================================================================

template <typename T>
void NoC<T>::reserve_congestion_mcast_union(
    OutQ& outq,
    long long now,
    int src_id,
    const std::array<int, NOC_MCAST_MAX_DESTS>& dst_ids,
    int dst_count,
    int len) const {

  const int svc = hop_service_cycles(len);

  // Dynamic allocation for port reservation tracking
  std::vector<std::array<bool, NUM_DIRS>> reserved(num_nodes_);
  std::vector<std::array<int, NUM_DIRS>>  min_hi(num_nodes_);

  for (int r = 0; r < num_nodes_; ++r) {
    for (int d = 0; d < NUM_DIRS; ++d) {
      reserved[r][d] = false;
      min_hi[r][d]   = std::numeric_limits<int>::max();
    }
  }

  // Mark all ports used by any destination path
  for (int di = 0; di < dst_count; ++di) {
    const int dst_id = dst_ids[di];
    if (dst_id < 0) {
      continue;
    }

    const auto path = build_xy_path(src_id, dst_id);
    for (std::size_t hi = 0; hi < path.size(); ++hi) {
      const int r = path[hi].router_id;
      const int d = path[hi].dir;

      if (r < 0 || r >= num_nodes_ || d < 0 || d >= NUM_DIRS) {
        continue;
      }

      reserved[r][d]   = true;
      const int hi_int = static_cast<int>(hi);
      if (hi_int < min_hi[r][d]) {
        min_hi[r][d] = hi_int;
      }
    }
  }

  // Reserve ports with minimum arrival time
  for (int r = 0; r < num_nodes_; ++r) {
    for (int d = 0; d < NUM_DIRS; ++d) {
      if (!reserved[r][d]) {
        continue;
      }

      const int hi = min_hi[r][d];
      if (hi == std::numeric_limits<int>::max()) {
        continue;
      }

      const long long arrival = now + 3LL * hi;

      if (outq[r][d].size() < static_cast<std::size_t>(OUTBUF_DEPTH)) {
        outq[r][d].push_back(OutEntry{arrival, svc});
      } else {
        outq[r][d].push_back(OutEntry{arrival, svc});
      }
    }
  }
}

// ===========================================================================
//                          Command Conversion
// ===========================================================================

template <typename T>
NocCmd<T> NoC<T>::make_unicast_from_mcast(const NocCmd<T>& mc, int di) const {
  NocCmd<T> uc = mc;

  const auto& d = mc.mcast_dsts[di];
  uc.dst_x   = d.dst_x;
  uc.dst_y   = d.dst_y;
  uc.dst_buf = d.dst_buf;
  uc.dst_idx = d.dst_idx;

  uc.is_mcast  = false;
  uc.mcast_num = 0;

  return uc;
}

// ===========================================================================
//                          Main Simulation Loop
// ===========================================================================

template <typename T>
void NoC<T>::run() {
  // Local state
  std::vector<std::deque<NocCmd<T>>> pending_cmds(num_nodes_);
  std::vector<TransferState>         active;
  std::vector<bool>                  node_send_busy(num_nodes_, false);
  std::vector<bool>                  node_recv_busy(num_nodes_, false);
  OutQ                               outq(num_nodes_);
  long long                          cycle = 0;

  noc_busy.write(false);

  // -------------------------------------------------------------------------
  // Main simulation loop
  // -------------------------------------------------------------------------
  while (true) {
    wait();
    ++cycle;

    // -----------------------------------------------------------------------
    // Phase 0: Congestion service - decrement remaining cycles
    // -----------------------------------------------------------------------
    for (int r = 0; r < num_nodes_; ++r) {
      for (int d = 0; d < NUM_DIRS; ++d) {
        auto& q = outq[r][d];
        if (q.empty()) {
          continue;
        }
        if (cycle < q.front().ready_at) {
          continue;
        }

        q.front().remaining -= 1;
        if (q.front().remaining <= 0) {
          q.pop_front();
        }
      }
    }

    // -----------------------------------------------------------------------
    // Phase 1: Read incoming commands into pending queues
    // -----------------------------------------------------------------------
    for (int nid = 0; nid < num_nodes_; ++nid) {
      while (noc_cmd_in[nid].num_available() > 0) {
        NocCmd<T> c = noc_cmd_in[nid].read();
        pending_cmds[nid].push_back(c);
      }
    }

    // -----------------------------------------------------------------------
    // Phase 2: Try to start new transfers
    // -----------------------------------------------------------------------
    for (int nid = 0; nid < num_nodes_; ++nid) {
      if (pending_cmds[nid].empty()) {
        continue;
      }

      const NocCmd<T>& c   = pending_cmds[nid].front();
      int              src = coord_to_id(c.src_x, c.src_y);

      if (node_send_busy[src]) {
        continue;
      }

      // Build destination list
      std::array<int, NOC_MCAST_MAX_DESTS> dst_ids{};
      dst_ids.fill(-1);

      bool is_mcast  = c.is_mcast;
      int  dst_count = 0;

      if (!is_mcast) {
        // Unicast: single destination
        int dst     = coord_to_id(c.dst_x, c.dst_y);
        dst_ids[0]  = dst;
        dst_count   = 1;
      } else {
        // Multicast: multiple destinations
        const int n = c.mcast_num.to_uint();
        dst_count   = std::min(n, NOC_MCAST_MAX_DESTS);

        std::vector<bool> seen_dst(num_nodes_, false);
        for (int i = 0; i < dst_count; ++i) {
          const auto& d = c.mcast_dsts[i];
          int dst       = coord_to_id(d.dst_x, d.dst_y);
          seen_dst[dst] = true;
          dst_ids[i]    = dst;
        }
      }

      // Check if any destination is busy
      bool any_dst_busy = false;
      for (int i = 0; i < dst_count; ++i) {
        int dst = dst_ids[i];
        if (dst < 0) {
          continue;
        }
        if (node_recv_busy[dst]) {
          any_dst_busy = true;
          break;
        }
      }
      if (any_dst_busy) {
        continue;
      }

      // Initialize transfer state
      TransferState ts{};
      ts.cmd       = c;
      ts.src_id    = src;
      ts.is_mcast  = is_mcast;
      ts.dst_count = dst_count;

      for (auto& d : ts.dsts) {
        d = DestState{};
      }

      const int len = c.length.to_uint();

      if (!is_mcast) {
        // Unicast latency calculation
        DestState d0;
        d0.dst_id = dst_ids[0];

        const int base_hop = hop_latency_cycles_unicast(c, c.dst_x, c.dst_y);
        const int wait     = estimate_and_reserve_congestion(outq, cycle, src,
                                                             d0.dst_id, len);
        d0.hop_left  = base_hop + wait;
        d0.delivered = false;
        ts.dsts[0]   = d0;

      } else {
        // Multicast latency calculation
        OutQ outq_snapshot = outq;

        std::array<int, NOC_MCAST_MAX_DESTS> wait_each{};
        wait_each.fill(0);

        for (int di = 0; di < dst_count; ++di) {
          wait_each[di] = estimate_congestion_wait_only(outq_snapshot, cycle,
                                                        src, dst_ids[di], len);
        }

        reserve_congestion_mcast_union(outq, cycle, src, dst_ids, dst_count, len);

        for (int di = 0; di < dst_count; ++di) {
          DestState dd;
          dd.dst_id = dst_ids[di];

          const int base_hop = hop_latency_cycles_unicast(
              c, c.mcast_dsts[di].dst_x, c.mcast_dsts[di].dst_y);

          dd.hop_left  = base_hop + wait_each[di];
          dd.delivered = false;
          ts.dsts[di]  = dd;
        }
      }

      ts.payload_ready = false;
      ts.payload.clear();

      // Activate transfer and mark nodes busy
      active.push_back(ts);
      node_send_busy[src] = true;

      for (int i = 0; i < dst_count; ++i) {
        int dst = dst_ids[i];
        if (dst >= 0) {
          node_recv_busy[dst] = true;
        }
      }

      pending_cmds[nid].pop_front();
    }

    // -----------------------------------------------------------------------
    // Phase 3: Progress active transfers
    // -----------------------------------------------------------------------
    for (auto it = active.begin(); it != active.end();) {
      TransferState& ts  = *it;
      const int      len = ts.cmd.length.to_int();

      // Decrement hop counters for ready payloads
      if (ts.payload_ready) {
        for (int di = 0; di < ts.dst_count; ++di) {
          if (!ts.dsts[di].delivered && ts.dsts[di].hop_left > 0) {
            --ts.dsts[di].hop_left;
          }
        }
      }

      // Try to read payload data
      if (!ts.payload_ready) {
        if (noc_data_in[ts.src_id].num_available() >= len) {
          ts.payload.clear();
          ts.payload.reserve(len);
          for (int i = 0; i < len; ++i) {
            ts.payload.push_back(noc_data_in[ts.src_id].read());
          }
          ts.payload_ready = true;
        }
      }

      // Deliver payload to destinations
      if (ts.payload_ready) {
        for (int di = 0; di < ts.dst_count; ++di) {
          DestState& d = ts.dsts[di];

          if (d.dst_id < 0)   { continue; }
          if (d.delivered)    { continue; }
          if (d.hop_left > 0) { continue; }

          const int dst = d.dst_id;

          // Check output availability
          if (noc_cmd_out[dst].num_free() == 0)   { continue; }
          if (noc_data_out[dst].num_free() < len) { continue; }

          // Write command
          if (!ts.is_mcast) {
            noc_cmd_out[dst].write(ts.cmd);
          } else {
            NocCmd<T> uc = make_unicast_from_mcast(ts.cmd, di);
            noc_cmd_out[dst].write(uc);
          }

          // Write payload data
          for (int i = 0; i < len; ++i) {
            noc_data_out[dst].write(ts.payload[i]);
          }

          d.delivered         = true;
          node_recv_busy[dst] = false;
        }
      }

      // Check if transfer is complete
      bool all_done = true;
      for (int di = 0; di < ts.dst_count; ++di) {
        if (!ts.dsts[di].delivered) {
          all_done = false;
          break;
        }
      }

      if (all_done) {
        node_send_busy[ts.src_id] = false;
        it = active.erase(it);
      } else {
        ++it;
      }
    }

    // -----------------------------------------------------------------------
    // Phase 4: Update NoC busy flag
    // -----------------------------------------------------------------------
    noc_busy.write(!active.empty());
  }
}

// ===========================================================================
//                          Explicit Template Instantiation
// ===========================================================================

template class NoC<sc_dt::sc_int<16>>;
