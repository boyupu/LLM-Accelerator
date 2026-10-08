#ifndef LLM_SIM_MAINCTRL_H
#define LLM_SIM_MAINCTRL_H

#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <systemc.h>

#include "utils/BaseInst.h"
#include "utils/buffer.h"
#include "utils/busyState.h"
#include "Core/MainCtrl/PortBundle.h"
#include "Core/MainCtrl/Decoder/Decoder.h"
#include "Core/MainCtrl/main_ctrl_params.h"

using namespace LLM_SIM_INST;
using namespace LLM_SIM_BUSY;


class MainCtrl : public sc_module {
public:

    SC_HAS_PROCESS(MainCtrl);


    // =========================================================
    // Constructor
    // =========================================================
    //
    // The instruction file passed here is the INITIAL program.
    //
    // For the first execution phase:
    //     the instruction file runs automatically when
    //     SystemC starts.
    //
    // For later execution phases:
    //     loadInstructions(...)
    //     startExecution()
    //
    MainCtrl(
        sc_module_name name,
        std::string inst_file_path
    );


    // =========================================================
    // Multi-phase instruction control
    // =========================================================

    // Change the instruction file used by the NEXT phase.
    //
    // This should only be called after the previous phase has
    // finished dispatching.
    //
    // The runner must additionally make sure the whole Core is
    // idle before loading a new phase.
    void loadInstructions(
        const std::string& path
    );


    // Start the instruction file selected by
    // loadInstructions().
    //
    // This is used for Layer 2 and later layers.
    //
    // Layer 1 does NOT need this function because the initial
    // instruction file runs automatically.
    void startExecution();


    // True means MainCtrl has dispatched every instruction in
    // the current execution phase.
    //
    // IMPORTANT:
    //
    // dispatchComplete() == true
    //
    // does NOT necessarily mean that Array / Vector / DMA /
    // DRAM have completed all of their work.
    //
    // The runner must still check the complete Core idle state.
    bool dispatchComplete() const
    {
        return dispatch_complete_;
    }


    // =========================================================
    // Clock
    // =========================================================

    sc_in_clk clk;


    // =========================================================
    // Instruction output ports
    // =========================================================

    sc_vector<buffer_out<BaseInstPtr_t>> array_inst_out;

    sc_vector<buffer_out<BaseInstPtr_t>> vector_inst_out;

    sc_vector<buffer_out<BaseInstPtr_t>> dma_inst_out;

    sc_vector<buffer_out<BaseInstPtr_t>> noc_inst_out;

    sc_vector<buffer_out<BaseInstPtr_t>> dram_inst_out;


    // =========================================================
    // Busy-state input ports
    // =========================================================

    sc_vector<sc_in<BaseBusyPtr_t>> array_busy_in;

    sc_vector<sc_in<BaseBusyPtr_t>> vector_busy_in;

    sc_vector<sc_in<BaseBusyPtr_t>> dma_busy_in;

    sc_vector<sc_in<BaseBusyPtr_t>> noc_busy_in;

    sc_vector<sc_in<BaseBusyPtr_t>> dram_busy_in;


private:

    // =========================================================
    // Multi-phase execution state
    // =========================================================


    // ---------------------------------------------------------
    // dispatch_complete_
    // ---------------------------------------------------------
    //
    // false:
    //     MainCtrl has not finished dispatching the current
    //     execution phase.
    //
    // true:
    //     Every instruction in the current phase has been
    //     dispatched.
    //
    // Initial value is FALSE because the constructor-provided
    // Layer 1 program has not run yet.
    //
    bool dispatch_complete_ = false;


    // ---------------------------------------------------------
    // execution_requested_
    // ---------------------------------------------------------
    //
    // true:
    //     run() should execute the currently selected
    //     instruction file.
    //
    // false:
    //     run() should wait for start_event_.
    //
    // IMPORTANT:
    //
    // Initial value MUST be true.
    //
    // This preserves the original behaviour:
    //
    //     Core<float> core(
    //         "core",
    //         "instructions.txt"
    //     );
    //
    //     sc_start(...);
    //
    // causes the initial instruction program to run
    // automatically.
    //
    // After Layer 1 finishes, run() waits until the runner calls
    // startExecution() for Layer 2.
    //
    bool execution_requested_ = true;


    // ---------------------------------------------------------
    // Current instruction file
    // ---------------------------------------------------------
    //
    // Initially this is the file passed to the constructor.
    //
    // Later it can be replaced using:
    //
    //     loadInstructions(...)
    //
    std::string inst_file_path_;


    // ---------------------------------------------------------
    // Start event
    // ---------------------------------------------------------
    //
    // Used for Layer 2 and later execution phases.
    //
    // Flow:
    //
    //     loadInstructions("layer2_core0.txt")
    //
    //                 |
    //                 v
    //
    //     startExecution()
    //
    //                 |
    //                 v
    //
    //     execution_requested_ = true
    //
    //                 |
    //                 v
    //
    //     start_event_.notify(...)
    //
    //                 |
    //                 v
    //
    //     run() wakes up
    //
    sc_event start_event_;


    // =========================================================
    // Instruction queue
    // =========================================================

    std::vector<BaseInstPtr_t> inst_queue_;


    // =========================================================
    // Controller helpers
    // =========================================================

    PortBundle* port_bundle_;

    Decoder* decoder_;


    // =========================================================
    // Scheduling helpers
    // =========================================================

    // Check whether dispatching an instruction would cause a
    // resource/data hazard.
    bool checkHazard(
        const BaseInstPtr_t& inst,
        const BaseBusyPtr_t& local_busy
    ) const;


    // Update the predicted local busy state immediately after
    // dispatch.
    void updateLocalBusy(
        const BaseInstPtr_t& inst,
        PortPair_t& pair
    ) const;


    // =========================================================
    // Persistent MainCtrl thread
    // =========================================================
    //
    // Desired execution behaviour:
    //
    //
    //     while (true)
    //     {
    //
    //         if (!execution_requested_)
    //         {
    //             wait(start_event_);
    //         }
    //
    //
    //         execution_requested_ = false;
    //
    //         dispatch_complete_ = false;
    //
    //
    //         clear instruction queue;
    //
    //         load current instruction file;
    //
    //         decode instructions;
    //
    //         dispatch instructions;
    //
    //
    //         dispatch_complete_ = true;
    //     }
    //
    //
    // First phase:
    //
    //     execution_requested_ == true
    //
    // therefore run() does NOT wait and Layer 1 starts
    // automatically.
    //
    //
    // Later phases:
    //
    //     execution_requested_ == false
    //
    // therefore run() waits for startExecution().
    //
    //
    void run();
};


#endif