#pragma once
#include "mem_types.h"
#include "Params.h"
#include <systemc.h>
#include <vector>

template <typename T>
class Array : public sc_core::sc_module {
public:
  SC_HAS_PROCESS(Array);

  // === Runtime Parameters ===
  const int dram_rows_;
  const int dram_cols_;

  // === Constants (使用 Params.h) ===
  static constexpr int TILE_SIZE = CBI::Array::TILE_SIZE;
  static constexpr int INPUT_BUFFER_SIZE = CBI::Array::INPUT_BUFFER_SIZE;
  static constexpr int OUTPUT_BUFFER_SIZE = CBI::Array::OUTPUT_BUFFER_SIZE;
  static constexpr int K_BUFFER_SIZE = CBI::Array::K_BUFFER_SIZE;
  static constexpr int V_BUFFER_SIZE = CBI::Array::V_BUFFER_SIZE;

  // === Ports ===
  sc_core::sc_in<bool> clk;

  // DRAM interface
  sc_core::sc_fifo_out<MemRowReadReq<T>> Array_mem_rd_req_rows;
  sc_core::sc_fifo_in<T> Array_mem_rd_data;

  // I/O Buffers
  sc_core::sc_vector<sc_core::sc_in<T>> Array_input_buffer;
  sc_core::sc_vector<sc_core::sc_out<T>> Array_output_buffer;

  // Control Signals
  sc_core::sc_out<bool> Array_busy;
  sc_core::sc_out<bool> Array_done;
  sc_core::sc_in<bool> Array_start;
  sc_core::sc_in<int> Array_mode;
  sc_core::sc_in<int> DIM;
  sc_core::sc_in<int> REPEAT;
  sc_core::sc_in<int> WEIGHT_ADDR;
  sc_core::sc_in<int> FIR_ADDR;
  sc_core::sc_in<int> SEC_ADDR;

  // Mode 2 specific
  sc_core::sc_in<int> seq_len;
  sc_core::sc_vector<sc_core::sc_in<T>> Array_K_buffer;
  sc_core::sc_in<int> head_num;

  // Mode 3 specific
  sc_core::sc_vector<sc_core::sc_in<T>> Array_V_buffer;

  Array(sc_core::sc_module_name name, int dram_rows, int dram_cols);

private:
  void run();
  void handle_mode_0();
  void handle_mode_1();
  void handle_mode_2();
  void handle_mode_3();
  void matrix_vector_mult(const std::vector<T> &x, const std::vector<T> &W,
                          int WR, int WC, std::vector<T> &y);
};

// The constructor implementation needs to be in the header for templates
// or moved to the .cpp and explicitly instantiated.
// Let's move the constructor to the .cpp file and add explicit instantiation.
template <typename T>
Array<T>::Array(sc_core::sc_module_name name, int dram_rows, int dram_cols)
    : sc_core::sc_module(name), dram_rows_(dram_rows), dram_cols_(dram_cols),
      clk("clk"),
      Array_mem_rd_req_rows("Array_mem_rd_req_rows"),
      Array_mem_rd_data("Array_mem_rd_data"),
      Array_input_buffer("Array_input_buffer", INPUT_BUFFER_SIZE),
      Array_output_buffer("Array_output_buffer", OUTPUT_BUFFER_SIZE),
      Array_busy("Array_busy"), Array_done("Array_done"),
      Array_start("Array_start"), Array_mode("Array_mode"), DIM("DIM"),
      REPEAT("REPEAT"), WEIGHT_ADDR("WEIGHT_ADDR"), FIR_ADDR("FIR_ADDR"),
      SEC_ADDR("SEC_ADDR"),
      // Mode 2
      seq_len("seq_len"),
      Array_K_buffer("Array_K_buffer", K_BUFFER_SIZE),
      head_num("head_num"),
      // Mode 3
      Array_V_buffer("Array_V_buffer", V_BUFFER_SIZE)
{
  SC_THREAD(run);
  sensitive << clk.pos();
  dont_initialize();
}