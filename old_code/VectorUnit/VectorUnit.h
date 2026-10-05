#ifndef VECTOR_H
#define VECTOR_H
#include <cmath>
#include <limits>
#include <string>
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

template <typename T, int VSIZE> class Vector : public sc_core::sc_module {
public:
  SC_HAS_PROCESS(Vector);

  // === Ports ===
  sc_core::sc_in<bool> clk;

  sc_core::sc_vector<sc_core::sc_in<T>> input_buffer;   // VSIZE
  sc_core::sc_vector<sc_core::sc_in<T>> weight_buffer;  // VSIZE
  sc_core::sc_vector<sc_core::sc_out<T>> output_buffer; // VSIZE

  sc_core::sc_in<int> DIM; // 有效元素數 n（計算區間為 [0, n)）
  sc_core::sc_out<bool> Vector_busy; // 對外 busy（唯一 writer）
  sc_core::sc_out<bool> Vector_done; // 對外 done 脈衝一拍（唯一 writer）

  // 舊版保留的控制腳位
  sc_core::sc_in<int> Vector_step;   // 目前未使用，但保留介面不動
  sc_core::sc_in<bool> vector_start; // 上升緣觸發
  sc_core::sc_in<int>
      vector_mode; // 0:rms, 1:rope, 2:softmax, 3:silu, 4:add, 5:mul

  Vector(sc_core::sc_module_name name)
      : sc_core::sc_module(name), clk("clk"),
        input_buffer("input_buffer", VSIZE),
        weight_buffer("weight_buffer", VSIZE),
        output_buffer("output_buffer", VSIZE), DIM("DIM"),
        Vector_busy("Vector_busy"), Vector_done("Vector_done"),
        Vector_step("Vector_step"), vector_start("vector_start"),
        vector_mode("vector_mode") {
    SC_THREAD(main_fsm);
    sensitive << clk.pos();
    dont_initialize();
  }

private:
  // === 延遲係數（每 128 elements 的週期數） ===
  inline static int rms_latency = 951;      // 固定延遲
  inline static int rope_latency = 22;      // per 128 elements
  inline static int rope_overhead = 3;      // 固定延遲
  inline static int silu_latency = 20;      // per 128 elements
  inline static int silu_overhead = 23;     // 固定開銷
  inline static int softmax_latency = 69;   // per 128 elements（另有固定開銷）
  inline static int softmax_overhead = 244; // 固定開銷
  inline static int add_latency = 11; // per 128 elements（element-wise add）
  inline static int mul_latency =
      11; // per 128 elements（element-wise mul，預設 11）
  inline static int elementwise_overhead = 14; // 固定開銷
  inline static int MAC = 980;                 // 固定開銷

  // === 內部狀態 ===
  enum Mode {
    IDLE = -1,
    RMS = 0,
    ROPE = 1,
    SOFTMAX = 2,
    SILU = 3,
    ADD = 4,
    MUL = 5
  };

  // 你原本會在 RMS 過程存下的值，保留語意
  T rms_value{};

  // 小工具：ceil(n/128)，n<=0 時回傳 0
  static int chunks128(int n) {
    if (n <= 0)
      return 0;
    return (n + 127) / 128;
  }

  // === 單執行緒主控 ===
  void main_fsm() {
    // 1) 初始狀態
    Vector_busy.write(false);
    Vector_done.write(false);

    bool prev_start = false; // 用來做 vector_start 上升緣偵測
    Mode cur = IDLE;

    // 2) 讓 output 在 reset 後有已知值（可選：不想清零可移除）
    for (int i = 0; i < VSIZE; ++i)
      output_buffer[i].write(T{});

    // 3) 同步主迴圈
    while (true) {
      wait(); // 每拍進來一次

      // 預設 done 為 0（done 是一拍脈衝）
      Vector_done.write(false);

      // 若閒置，偵測 start 上升緣並鎖存模式
      if (cur == IDLE) {
        const bool start_now = vector_start.read();
        const bool start_rise = (start_now && !prev_start);

        if (start_rise) {
          const int m = vector_mode.read();
          switch (m) {
          case 0:
            cur = RMS;
            break;
          case 1:
            cur = ROPE;
            break;
          case 2:
            cur = SOFTMAX;
            break;
          case 3:
            cur = SILU;
            break;
          case 4:
            cur = ADD;
            break; // element-wise 加法
          case 5:
            cur = MUL;
            break; // ★ 新增：element-wise 乘法
          default:
            SC_REPORT_ERROR(this->name(),
                            "Invalid vector_mode; return to IDLE");
            cur = IDLE;
            break;
          }
          if (cur != IDLE) {
            Vector_busy.write(true); // 進入工作狀態
          }
        }
      }

      // 依目前模式執行對應工作（包含延遲 wait 與輸出）
      switch (cur) {
      case RMS: {
        double sum_sq = 0.0;
        for (int i = 0; i < VSIZE; ++i) {
          const double x = static_cast<double>(input_buffer[i].read());
          sum_sq += x * x;
        }
        double rms = std::sqrt(sum_sq / static_cast<double>(VSIZE));
        if (rms == 0.0) {
          rms = 1.0;
          SC_REPORT_ERROR(this->name(),
                          "RMS is zero, set to 1.0 to avoid division by zero");
        }
        rms_value = static_cast<T>(rms);

        for (int k = 0; k < rms_latency; ++k)
          wait();

        for (int i = 0; i < VSIZE; ++i) {
          const double in_val = static_cast<double>(input_buffer[i].read());
          const double w_val = static_cast<double>(weight_buffer[i].read());
          const double norm = (in_val * w_val) / (rms + 1e-5); // avoid div zero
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
        if (useN <= 0) {
          useN = 0;
          SC_REPORT_ERROR(this->name(), "ROPE dimension <= 0, clamped to 0");
        }
        if (useN > VSIZE) {
          useN = VSIZE;
          SC_REPORT_ERROR(this->name(),
                          "ROPE dimension > VSIZE, clamped to VSIZE");
        }

        const int rope_chunks = chunks128(useN);
        for (int k = 0; k < (rope_chunks - 1) * rope_latency + rope_overhead;
             ++k)
          wait();

        const int pairs = useN / 2;
        for (int k = 0; k < pairs; ++k) {
          const int i0 = 2 * k, i1 = i0 + 1;
          const double a = static_cast<double>(input_buffer[i0].read());
          const double b = static_cast<double>(input_buffer[i1].read());
          const double c = static_cast<double>(weight_buffer[i0].read()); // cos
          const double d = static_cast<double>(weight_buffer[i1].read()); // sin
          const double y0 = (a * c) - (b * d);
          const double y1 = (a * d) + (b * c);
          output_buffer[i0].write(static_cast<T>(y0));
          output_buffer[i1].write(static_cast<T>(y1));
        }
        if (useN % 2 == 1) {
          SC_REPORT_ERROR(this->name(),
                          "ROPE dimension is odd, last element unchanged");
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
        if (n <= 0) {
          n = 0;
          SC_REPORT_ERROR(this->name(), "SOFTMAX dimension <= 0, clamped to 0");
        }
        if (n > VSIZE) {
          n = VSIZE;
          SC_REPORT_ERROR(this->name(),
                          "SOFTMAX dimension > VSIZE, clamped to VSIZE");
        }

        if (n == 0) {
          SC_REPORT_ERROR(this->name(),
                          "SOFTMAX dimension is 0, no operation performed");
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
          if (x > x_max)
            x_max = x;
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
        const int total_softmax_wait =
            softmax_chunks * softmax_latency + softmax_overhead;
        for (int k = 0; k < total_softmax_wait; ++k)
          wait();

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
        if (n <= 0) {
          n = 0;
          SC_REPORT_ERROR(this->name(), "SILU dimension <= 0, clamped to 0");
        }
        if (n > VSIZE) {
          n = VSIZE;
          SC_REPORT_ERROR(this->name(),
                          "SILU dimension > VSIZE, clamped to VSIZE");
        }

        if (n == 0) {
          Vector_busy.write(false);
          Vector_done.write(true);
          wait();
          Vector_done.write(false);
          cur = IDLE;
          break;
        }

        const int silu_chunks = chunks128(n);
        for (int k = 0; k < (silu_chunks - 1) * silu_latency + silu_overhead;
             ++k)
          wait();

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
        if (n <= 0) {
          n = 0;
          SC_REPORT_ERROR(this->name(), "ADD dimension <= 0, clamped to 0");
        }
        if (n > VSIZE) {
          n = VSIZE;
          SC_REPORT_ERROR(this->name(),
                          "ADD dimension > VSIZE, clamped to VSIZE");
        }

        if (n == 0) {
          Vector_busy.write(false);
          Vector_done.write(true);
          wait();
          Vector_done.write(false);
          cur = IDLE;
          break;
        }

        const int add_chunks = chunks128(n);
        for (int k = 0;
             k < (add_chunks - 1) * add_latency + elementwise_overhead; ++k)
          wait();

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

      case MUL: { // ★ 新增：element-wise 乘法
        int n = DIM.read();
        if (n <= 0) {
          n = 0;
          SC_REPORT_ERROR(this->name(), "MUL dimension <= 0, clamped to 0");
        }
        if (n > VSIZE) {
          n = VSIZE;
          SC_REPORT_ERROR(this->name(),
                          "MUL dimension > VSIZE, clamped to VSIZE");
        }

        if (n == 0) {
          Vector_busy.write(false);
          Vector_done.write(true);
          wait();
          Vector_done.write(false);
          cur = IDLE;
          break;
        }

        // 可選延遲：每 128 elements mul_latency 週期
        const int mul_chunks = chunks128(n);
        for (int k = 0;
             k < (mul_chunks - 1) * mul_latency + elementwise_overhead; ++k)
          wait();

        // 前 n 個做逐項相乘
        for (int i = 0; i < n; ++i) {
          const double a = static_cast<double>(input_buffer[i].read());
          const double b = static_cast<double>(weight_buffer[i].read());
          output_buffer[i].write(static_cast<T>(a * b));
        }
        // [n..VSIZE-1] 不動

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
        // 空轉即可
        break;
      }

      // 更新上緣偵測暫存
      prev_start = vector_start.read();
    } // while(true)
  } // main_fsm
};

#endif // VECTOR_H