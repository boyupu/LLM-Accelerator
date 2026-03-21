#ifndef CBI_VECTOR_H
#define CBI_VECTOR_H
#include "Params.h"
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

template <typename T> class Vector : public sc_core::sc_module {
public:
  SC_HAS_PROCESS(Vector);

  // === Ports ===
  sc_core::sc_in<bool> clk;

  sc_core::sc_vector<sc_core::sc_in<T>> input_buffer;   // vsize_
  sc_core::sc_vector<sc_core::sc_in<T>> weight_buffer;  // vsize_
  sc_core::sc_vector<sc_core::sc_out<T>> output_buffer; // vsize_

  sc_core::sc_in<int> DIM; // softmax/silu/rope/add/mul 的有效長度（從 0 開始）
  sc_core::sc_out<bool> Vector_busy; // 對外 busy（唯一 writer）
  sc_core::sc_out<bool> Vector_done; // 對外 done 脈衝一拍（唯一 writer）

  // 舊版保留的控制腳位
  sc_core::sc_in<int> Vector_step;   // 目前未使用，但保留介面不動
  sc_core::sc_in<bool> vector_start; // 上升緣觸發
  sc_core::sc_in<int>
      vector_mode; // 0:rms, 1:rope, 2:softmax, 3:silu, 4:add, 5:mul

  Vector(sc_core::sc_module_name name, int vsize);

private:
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
  void main_fsm();

  // === Runtime parameter ===
  int vsize_;
};

#endif // VECTOR_H