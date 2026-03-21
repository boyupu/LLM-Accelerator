#include "VectorUnit.h"
#include <cmath>
#include <limits>
#include <vector>

// Constructor
template <typename T>
Vector<T>::Vector(sc_core::sc_module_name name, int vsize)
    : sc_core::sc_module(name), clk("clk"),
      input_buffer("input_buffer", vsize),
      weight_buffer("weight_buffer", vsize),
      output_buffer("output_buffer", vsize), DIM("DIM"),
      Vector_busy("Vector_busy"), Vector_done("Vector_done"),
      Vector_step("Vector_step"), vector_start("vector_start"),
      vector_mode("vector_mode"), vsize_(vsize) {
  SC_THREAD(main_fsm);
  sensitive << clk.pos();
  dont_initialize();
}

// main_fsm implementation
template <typename T>
void Vector<T>::main_fsm() {
  Vector_busy.write(false);
  Vector_done.write(false);

  bool prev_start = false;
  Mode cur = IDLE;

  for (int i = 0; i < vsize_; ++i)
    output_buffer[i].write(T{});

  while (true) {
    wait();
    Vector_done.write(false);

    if (cur == IDLE) {
      const bool start_now = vector_start.read();
      const bool start_rise = (start_now && !prev_start);

      if (start_rise) {
        const int m = vector_mode.read();
        switch (m) {
        case 0: cur = RMS; break;
        case 1: cur = ROPE; break;
        case 2: cur = SOFTMAX; break;
        case 3: cur = SILU; break;
        case 4: cur = ADD; break;
        case 5: cur = MUL; break;
        default:
          SC_REPORT_ERROR(this->name(), "Invalid vector_mode; return to IDLE");
          cur = IDLE;
          break;
        }
        if (cur != IDLE) {
          Vector_busy.write(true);
        }
      }
    }

    switch (cur) {
    case RMS: {
      double sum_sq = 0.0;
      for (int i = 0; i < vsize_; ++i) {
        const double x = static_cast<double>(input_buffer[i].read());
        sum_sq += x * x;
      }
      double rms = std::sqrt(sum_sq / static_cast<double>(vsize_));
      if (rms == 0.0) {
        rms = 1.0;
        SC_REPORT_ERROR(this->name(), "RMS is zero, set to 1.0 to avoid division by zero");
      }
      rms_value = static_cast<T>(rms);

      for (int k = 0; k < CBI::Vector::rms_latency; ++k) wait();

      for (int i = 0; i < vsize_; ++i) {
        const double in_val = static_cast<double>(input_buffer[i].read());
        const double w_val = static_cast<double>(weight_buffer[i].read());
        const double norm = (in_val * w_val) / rms;
        output_buffer[i].write(static_cast<T>(norm));
      }

      Vector_busy.write(false);
      Vector_done.write(true);
      wait();
      Vector_done.write(false);
      cur = IDLE;
      break;
    }

    case ROPE: {
      int useN = DIM.read();
      if (useN <= 0) { useN = 0; SC_REPORT_ERROR(this->name(), "ROPE dimension <= 0, clamped to 0"); }
      if (useN > vsize_) { useN = vsize_; SC_REPORT_ERROR(this->name(), "ROPE dimension > vsize_, clamped to vsize_"); }

      const int rope_chunks = chunks128(useN);
      for (int k = 0; k < (rope_chunks - 1) * CBI::Vector::rope_latency + CBI::Vector::rope_overhead; ++k) wait();

      const int pairs = useN / 2;
      for (int k = 0; k < pairs; ++k) {
        const int i0 = 2 * k, i1 = i0 + 1;
        const double a = static_cast<double>(input_buffer[i0].read());
        const double b = static_cast<double>(input_buffer[i1].read());
        const double c = static_cast<double>(weight_buffer[i0].read());
        const double d = static_cast<double>(weight_buffer[i1].read());
        const double y0 = (a * c) - (b * d);
        const double y1 = (a * c) + (b * d);
        output_buffer[i0].write(static_cast<T>(y0));
        output_buffer[i1].write(static_cast<T>(y1));
      }
      if (useN % 2 == 1) {
        SC_REPORT_ERROR(this->name(), "ROPE dimension is odd, last element unchanged");
        const int last = useN - 1;
        output_buffer[last].write(static_cast<T>(input_buffer[last].read()));
      }

      Vector_busy.write(false);
      Vector_done.write(true);
      wait();
      Vector_done.write(false);
      cur = IDLE;
      break;
    }

    case SOFTMAX: {
      int n = DIM.read();
      if (n <= 0) { n = 0; SC_REPORT_ERROR(this->name(), "SOFTMAX dimension <= 0, clamped to 0"); }
      if (n > vsize_) { n = vsize_; SC_REPORT_ERROR(this->name(), "SOFTMAX dimension > vsize_, clamped to vsize_"); }

      if (n == 0) {
        SC_REPORT_ERROR(this->name(), "SOFTMAX dimension is 0, no operation performed");
        Vector_busy.write(false);
        Vector_done.write(true);
        wait();
        Vector_done.write(false);
        cur = IDLE;
        break;
      }

      double x_max = -std::numeric_limits<double>::infinity();
      for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(input_buffer[i].read());
        if (x > x_max) x_max = x;
      }
      std::vector<double> exps(n);
      double denom = 0.0;
      for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(input_buffer[i].read());
        const double e = std::exp(x - x_max);
        exps[i] = e;
        denom += e;
      }

      const int softmax_chunks = chunks128(n);
      const int total_softmax_wait = softmax_chunks * CBI::Vector::softmax_latency + CBI::Vector::softmax_overhead;
      for (int k = 0; k < total_softmax_wait; ++k) wait();

      for (int i = 0; i < n; ++i) {
        const double p = exps[i] / denom;
        output_buffer[i].write(static_cast<T>(p));
      }

      Vector_busy.write(false);
      Vector_done.write(true);
      wait();
      Vector_done.write(false);
      cur = IDLE;
      break;
    }

    case SILU: {
      int n = DIM.read();
      if (n <= 0) { n = 0; SC_REPORT_ERROR(this->name(), "SILU dimension <= 0, clamped to 0"); }
      if (n > vsize_) { n = vsize_; SC_REPORT_ERROR(this->name(), "SILU dimension > vsize_, clamped to vsize_"); }

      if (n == 0) {
        Vector_busy.write(false);
        Vector_done.write(true);
        wait();
        Vector_done.write(false);
        cur = IDLE;
        break;
      }

      const int silu_chunks = chunks128(n);
      for (int k = 0; k < (silu_chunks - 1) * CBI::Vector::silu_latency + CBI::Vector::silu_overhead; ++k) wait();

      for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(input_buffer[i].read());
        double sigmoid;
        if (x >= 0.0) {
          const double z = std::exp(-x);
          sigmoid = 1.0 / (1.0 + z);
        } else {
          const double z = std::exp(x);
          sigmoid = z / (1.0 + z);
        }
        const double y = x * sigmoid;
        output_buffer[i].write(static_cast<T>(y));
      }

      Vector_busy.write(false);
      Vector_done.write(true);
      wait();
      Vector_done.write(false);
      cur = IDLE;
      break;
    }

    case ADD: {
      int n = DIM.read();
      if (n <= 0) { n = 0; SC_REPORT_ERROR(this->name(), "ADD dimension <= 0, clamped to 0"); }
      if (n > vsize_) { n = vsize_; SC_REPORT_ERROR(this->name(), "ADD dimension > vsize_, clamped to vsize_"); }

      if (n == 0) {
        Vector_busy.write(false);
        Vector_done.write(true);
        wait();
        Vector_done.write(false);
        cur = IDLE;
        break;
      }

      const int add_chunks = chunks128(n);
      for (int k = 0; k < (add_chunks - 1) * CBI::Vector::add_latency + CBI::Vector::elementwise_overhead; ++k) wait();

      for (int i = 0; i < n; ++i) {
        const double a = static_cast<double>(input_buffer[i].read());
        const double b = static_cast<double>(weight_buffer[i].read());
        output_buffer[i].write(static_cast<T>(a + b));
      }

      Vector_busy.write(false);
      Vector_done.write(true);
      wait();
      Vector_done.write(false);
      cur = IDLE;
      break;
    }

    case MUL: {
      int n = DIM.read();
      if (n <= 0) { n = 0; SC_REPORT_ERROR(this->name(), "MUL dimension <= 0, clamped to 0"); }
      if (n > vsize_) { n = vsize_; SC_REPORT_ERROR(this->name(), "MUL dimension > vsize_, clamped to vsize_"); }

      if (n == 0) {
        Vector_busy.write(false);
        Vector_done.write(true);
        wait();
        Vector_done.write(false);
        cur = IDLE;
        break;
      }

      const int mul_chunks = chunks128(n);
      for (int k = 0; k < (mul_chunks - 1) * CBI::Vector::mul_latency + CBI::Vector::elementwise_overhead; ++k) wait();

      for (int i = 0; i < n; ++i) {
        const double a = static_cast<double>(input_buffer[i].read());
        const double b = static_cast<double>(weight_buffer[i].read());
        output_buffer[i].write(static_cast<T>(a * b));
      }

      Vector_busy.write(false);
      Vector_done.write(true);
      wait();
      Vector_done.write(false);
      cur = IDLE;
      break;
    }

    case IDLE:
      break;
    default:
      break;
    }

    prev_start = vector_start.read();
  }
}

// Explicit template instantiation
template class Vector<sc_dt::sc_int<16>>;
