// Focused integration check: simultaneous reads/writes on four DRAMSim clients
// must contend for one bandwidth budget, while an isolated request does not.
#include "DRAM_sim/DRAMSim.h"
#include <filesystem>
#include <iostream>

class Client : public sc_module {
public:
    sc_in_clk clk;
    buffer<LLM_SIM_DRAM::ReqPtr_t> request;
    sc_fifo<LLM_SIM_DATA::DataPtr_t<float>> reads, writes;
    sc_buffer<LLM_SIM_BUSY::DRAMBusyPtr_t> busy;
    DataManager<float> data;
    DRAMSim<float> dram;
    bool done = false, correct = false;
    double finish_ns = 0;
    SC_HAS_PROCESS(Client);

    Client(sc_module_name name, LLM_SIM_DRAM::TimingConfig timing,
           std::string path, bool read)
        : sc_module(name), request("request"), reads("reads", 1), writes("writes", 1),
          busy("busy"), dram("dram", &data, 1, timing), path_(std::move(path)), read_(read) {
        dram.clk(clk);
        dram.req_port[0](request);
        dram.read_port[0](reads);
        dram.write_port[0](writes);
        dram.dram_busy_out(busy);
        SC_THREAD(run);
    }
private:
    std::string path_;
    bool read_;
    void run() {
        wait(clk.posedge_event());
        auto address = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(path_, 0, 1024);
        auto req = std::make_shared<LLM_SIM_DRAM::Req_t>(address, 256, read_);
        if (!request.nb_write(req)) throw std::runtime_error("Test request rejected");
        std::vector<float> values;
        if (read_) {
            values = reads.read()->value;
        } else {
            auto packet = std::make_shared<LLM_SIM_DATA::Data_t<float>>();
            packet->value.assign(256, 1.0f);
            writes.write(packet);
            do { wait(clk.posedge_event()); } while (!busy.read() || !busy.read()->isBusy());
            do { wait(clk.posedge_event()); } while (busy.read()->isBusy());
            values = data.read_data(address);
        }
        correct = values == std::vector<float>(256, 1.0f);
        finish_ns = sc_time_stamp() / sc_time(1, SC_NS);
        done = true;
    }
};

int sc_main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "Usage: test_shared_dram OUTPUT_DIRECTORY\n"; return 2; }
    std::filesystem::create_directories(argv[1]);
    const auto input = (std::filesystem::path(argv[1]) / "input.bin").string();
    const auto output = (std::filesystem::path(argv[1]) / "output.bin").string();
    DataManager<float> data;
    data.write_data(std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(input, 0, 1024),
                    std::vector<float>(256, 1.0f));
    LLM_SIM_DRAM::TimingConfig timing;
    timing.comparable_memory = true;
    timing.base_cycles = LLM_SIM_DRAM::MLP_DRAM_BASE_CYCLES;
    timing.bytes_per_cycle = static_cast<double>(LLM_SIM_DRAM::MLP_DRAM_TRANSFER_BYTES)
                              / LLM_SIM_DRAM::MLP_DRAM_TRANSFER_CYCLES;
    timing.shared_bandwidth = std::make_shared<LLM_SIM_DRAM::SharedBandwidth>(
        timing.bytes_per_cycle, sc_time(1, SC_NS));
    const auto shared = timing.shared_bandwidth;
    sc_clock clk("clk", 1, SC_NS);
    std::vector<std::unique_ptr<Client>> clients;
    for (int i = 0; i < 4; ++i) {
        const std::string name = "shared" + std::to_string(i);
        clients.emplace_back(std::make_unique<Client>(name.c_str(), timing, i == 3 ? output : input, i != 3));
        clients.back()->clk(clk);
    }
    timing.shared_bandwidth = std::make_shared<LLM_SIM_DRAM::SharedBandwidth>(
        timing.bytes_per_cycle, sc_time(1, SC_NS));
    const auto isolated = timing.shared_bandwidth;
    Client control("isolated", timing, input, true);
    control.clk(clk);
    sc_start(1000, SC_NS);
    bool pass = control.done && control.correct && isolated->queuedCycles() == 0;
    for (const auto& client : clients) pass = pass && client->done && client->correct;
    pass = pass && shared->requests() == 4 && shared->bytes() == 4096
                && shared->readBytes() == 3072 && shared->writeBytes() == 1024
                && shared->serviceCycles() == 160 && shared->queuedCycles() == 240;
    std::cout << (pass ? "PASS" : "FAIL") << ": four mixed read/write requests share one bus; "
              << "service=" << shared->serviceCycles() << ", queue=" << shared->queuedCycles()
              << "; isolated queue=" << isolated->queuedCycles() << '\n';
    return pass ? 0 : 1;
}
