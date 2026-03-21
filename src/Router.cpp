#include "Router.h"

// ===========================================================================
//                              Constructor
// ===========================================================================

template <typename T>
Router<T>::Router(sc_core::sc_module_name name, int dram_cols)
    : sc_core::sc_module(name),
      dram_cols_(dram_cols) {
  bufs.fill(nullptr);
  shadow_bufs.fill(nullptr);

  SC_THREAD(send_fsm);
  sensitive << clk.pos();

  SC_THREAD(recv_fsm);
  sensitive << clk.pos();
}

// ===========================================================================
//                          Payload Transmission
// ===========================================================================
// SEND payload with cycle cost:
//   - Each cycle inject up to NOC_LANES elements
//   - If FIFO full, stop for this cycle and retry next cycle
//   => If always writable: cycles = ceil(len / NOC_LANES)
// ===========================================================================

template <typename T>
void Router<T>::send_payload_chunked(
    sc_core::sc_vector<sc_core::sc_signal<T>>* src_vec,
    uint16_t base,
    uint16_t len) {

  uint16_t i = 0;

  while (i < len) {
    // 1 cycle per burst (up to NOC_LANES flits)
    wait(clk.posedge_event());

    int sent = 0;
    while (sent < NOC_LANES && i < len) {
      T v = (*src_vec)[base + i].read();

      // Non-blocking write: if can't write, count as backpressure
      // (stall to next cycle)
      if (Router_data_out.nb_write(v)) {
        ++i;
        ++sent;
      } else {
        // FIFO full -> waste remaining lanes this cycle, retry next cycle
        break;
      }
    }
  }
}

// ===========================================================================
//                              SEND FSM
// ===========================================================================

template <typename T>
void Router<T>::send_fsm() {
  // Initialize outputs
  Router_send_busy.write(false);
  Router_send_done.write(false);

  wait();  // Avoid time0 glitches

  while (true) {
    // Wait for send request
    do {
      wait();
    } while (!start.read() || !is_send.read());

    Router_send_busy.write(true);
    Router_send_done.write(false);

    // Execute send operation
    if (is_mcast.read()) {
      do_send_multicast_native();
    } else {
      do_send_unicast();
    }

    Router_send_busy.write(false);

    // Signal completion
    wait();
    Router_send_done.write(true);
    wait();
    Router_send_done.write(false);
  }
}

// ===========================================================================
//                              RECV FSM
// ===========================================================================

template <typename T>
void Router<T>::recv_fsm() {
  // Initialize outputs
  Router_recv_busy.write(false);
  Router_recv_done.write(false);
  recv_dst_buf_valid.write(false);
  recv_dst_buf.write(0);

  wait();  // Avoid time0 glitches

  while (true) {
    // Wait for receive request
    do {
      wait();
    } while (!start.read() || is_send.read());

    Router_recv_busy.write(true);
    Router_recv_done.write(false);

    // Step 1: Read command from NoC
    NocCmd<T> cmd = Router_cmd_in.read();

    // Step 2: Tell Core_Controller which dst_buf this recv will write
    recv_dst_buf.write(cmd.dst_buf);
    recv_dst_buf_valid.write(true);

    // Ensure valid is held until next posedge (Core_Controller can see it)
    wait(clk.posedge_event());

    // Step 3: Wait for controller grant (scoreboard ready)
    do {
      wait(clk.posedge_event());
    } while (!recv_buf_grant.read());

    // Critical: Deassert valid after grant to avoid overlap with next case
    recv_dst_buf_valid.write(false);

    // Step 4: Receive payload
    do_recv(cmd);

    Router_recv_busy.write(false);

    // Signal completion
    wait();
    Router_recv_done.write(true);
    wait();
    Router_recv_done.write(false);

    recv_dst_buf_valid.write(false);
  }
}

// ===========================================================================
//                      SEND Unicast: Local SRAM -> NoC
// ===========================================================================

template <typename T>
void Router<T>::do_send_unicast() {
  // Build command
  NocCmd<T> cmd;
  cmd.src_x   = src_x.read();
  cmd.src_y   = src_y.read();
  cmd.dst_x   = dst_x.read();
  cmd.dst_y   = dst_y.read();
  cmd.src_buf = src_buf.read();
  cmd.dst_buf = dst_buf.read();
  cmd.src_idx = src_idx.read();
  cmd.dst_idx = dst_idx.read();
  cmd.length  = length.read();

  cmd.is_mcast  = false;
  cmd.mcast_num = 0;

  const uint16_t srcb = cmd.src_buf.to_uint();
  const uint16_t len  = cmd.length;
  const uint16_t base = cmd.src_idx;

  // Validate source buffer
  if (srcb >= bufs.size()) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_send_unicast(): invalid src_buf index");
    return;
  }

  auto* src_vec = bufs[srcb];
  if (!src_vec) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_send_unicast(): src_vec is nullptr (buf not bound)");
    return;
  }

  // Validate range
  {
    const std::size_t vec_size = src_vec->size();
    const std::size_t base_z   = base;
    const std::size_t len_z    = len;

    if (base_z + len_z > vec_size) {
      SC_REPORT_ERROR(this->name(),
                      "Router do_send_unicast(): read out of range "
                      "(src_idx+len > buf size)");
      return;
    }
  }

  // Send command and payload
  Router_cmd_out.write(cmd);
  send_payload_chunked(src_vec, base, len);
}

// ===========================================================================
//                 SEND Multicast (Native): Local SRAM -> NoC
// ===========================================================================
// - Send single is_mcast cmd (with dest list)
// - Inject payload only once (len elements)
// - NoC handles replication/delivery to all destinations
// ===========================================================================

template <typename T>
void Router<T>::do_send_multicast_native() {
  const uint16_t srcb = src_buf.read().to_uint();
  const uint16_t len  = length.read().to_uint();
  const uint16_t base = src_idx.read().to_uint();

  // Validate source buffer
  if (srcb >= bufs.size()) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_send_multicast_native(): invalid src_buf index");
    return;
  }

  auto* src_vec = bufs[srcb];
  if (!src_vec) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_send_multicast_native(): "
                    "src_vec is nullptr (buf not bound)");
    return;
  }

  // Validate range
  {
    const std::size_t vec_size = src_vec->size();
    const std::size_t base_z   = base;
    const std::size_t len_z    = len;

    if (base_z + len_z > vec_size) {
      SC_REPORT_ERROR(this->name(),
                      "Router do_send_multicast_native(): read out of range "
                      "(src_idx+len > buf size)");
      return;
    }
  }

  // Validate multicast count
  const int num = mcast_num.read().to_int();
  if (num <= 0 || num > MAX_MCAST_DESTS) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_send_multicast_native(): invalid mcast_num");
    return;
  }

  // Build multicast command
  NocCmd<T> mc;
  mc.src_x   = src_x.read();
  mc.src_y   = src_y.read();
  mc.src_buf = src_buf.read();
  mc.src_idx = src_idx.read();
  mc.length  = length.read();

  // Keep legacy dst_* fields meaningful (use dest[0]) for debug
  mc.dst_x   = mcast_dst_x[0].read();
  mc.dst_y   = mcast_dst_y[0].read();
  mc.dst_buf = mcast_dst_buf[0].read();
  mc.dst_idx = mcast_dst_idx[0].read();

  mc.is_mcast  = true;
  mc.mcast_num = num;

  // Fill destination list into command
  for (int di = 0; di < num; ++di) {
    mc.mcast_dsts[di].dst_x   = mcast_dst_x[di].read();
    mc.mcast_dsts[di].dst_y   = mcast_dst_y[di].read();
    mc.mcast_dsts[di].dst_buf = mcast_dst_buf[di].read();
    mc.mcast_dsts[di].dst_idx = mcast_dst_idx[di].read();
  }

  // Inject multicast command once
  Router_cmd_out.write(mc);

  // Inject payload once
  send_payload_chunked(src_vec, base, len);
}

// ===========================================================================
//                   RECV: NoC -> Local SRAM (Shadow Buffer)
// ===========================================================================
// Write to shadow buffer first, TCore commits later
// ===========================================================================

template <typename T>
void Router<T>::do_recv(const NocCmd<T>& cmd) {
  const uint16_t len  = cmd.length;
  const uint16_t dstb = cmd.dst_buf.to_uint();
  const uint16_t base = cmd.dst_idx;

  // Validate destination buffer
  if (dstb >= bufs.size()) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_recv(): invalid dst_buf index");
    for (uint16_t i = 0; i < len; ++i) {
      (void)Router_data_in.read();
    }
    return;
  }

  auto* dst_vec    = bufs[dstb];
  auto* shadow_vec = shadow_bufs[dstb];

  if (!dst_vec) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_recv(): dst_vec is nullptr (buf not bound)");
    for (uint16_t i = 0; i < len; ++i) {
      (void)Router_data_in.read();
    }
    return;
  }

  // Validate range
  const std::size_t vec_size = dst_vec->size();
  const std::size_t base_z   = base;
  const std::size_t len_z    = len;

  if (base_z + len_z > vec_size) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_recv(): write out of range "
                    "(dst_idx+len > buf size)");
    for (uint16_t i = 0; i < len; ++i) {
      (void)Router_data_in.read();
    }
    return;
  }

  // Fallback: No shadow buffer -> direct write
  if (!shadow_vec) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_recv(): shadow_bufs[dstb] is nullptr, "
                    "write direct to sc_signal");

    uint16_t i = 0;
    while (i < len) {
      wait(clk.posedge_event());
      const int chunk = std::min<int>(NOC_LANES, (int)len - (int)i);

      for (int k = 0; k < chunk; ++k) {
        T v = Router_data_in.read();
        (*dst_vec)[base + i].write(v);
        ++i;
      }
    }
    return;
  }

  // Resize shadow buffer if needed
  if (shadow_vec->size() < vec_size) {
    SC_REPORT_ERROR(this->name(),
                    "Router do_recv(): shadow smaller than real buffer, resizing");
    shadow_vec->resize(vec_size, T(0));
  }

  // Write to shadow buffer (per cycle up to NOC_LANES flits)
  uint16_t i = 0;
  while (i < len) {
    wait(clk.posedge_event());
    const int chunk = std::min<int>(NOC_LANES, (int)len - (int)i);

    for (int k = 0; k < chunk; ++k) {
      T v = Router_data_in.read();
      (*shadow_vec)[base + i] = v;
      ++i;
    }
  }
}

// ===========================================================================
//                      Explicit Template Instantiation
// ===========================================================================

template class Router<sc_dt::sc_int<16>>;
