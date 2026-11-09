#include <systemc.h>
#include <stdexcept>
#include <iostream>
#include "NoC_sim/NoC_sim.h"

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static LLM_SIM_NOC::PacketPtr_t<float> packet(int src, std::vector<int> dst, int size = 8) {
    auto p = std::make_shared<LLM_SIM_NOC::Packet_t<float>>();
    p->src_id = src;
    p->dst_ids = std::move(dst);
    p->flit_size = size;
    p->cast_type = LLM_SIM_NOC::CastType::MULTICAST;
    p->payload.data = {1.25f, -2.5f};
    return p;
}

static void formulas() {
    using namespace LLM_SIM_NOC;
    RouteAlgo route;
    NoCLat model;
    AllOutQ_t queues(NODE_NUM, std::vector<OutQ_t>(4));
    const auto paths = route.get_path(0, std::vector<int>{1, 2}).second;
    require(paths.at(1).at(0).curr_id == 0, "XY must reserve sender output");
    require(paths.at(2).at(1).curr_id == 1, "second hop sender");
    auto p = packet(0, {1, 2});
    auto [lat, reservations] = model.get_latency(queues, *p, paths, 100);
    require(lat.at(1) == 6 && lat.at(2) == 12, "unchanged per-hop formula");
    size_t count = 0;
    for (const auto& hop : reservations) {
        for (auto [dir, start] : hop.dir_dist) {
            ++count;
            require(start == (hop.curr_id == 0 ? 100u : 106u), "absolute start cycle");
            queues[hop.curr_id][static_cast<size_t>(dir)].push({start, 3});
        }
    }
    require(count == 2, "multicast shared prefix must reserve once");
    // A different destination shares the already booked 0-East and 1-East ports.
    auto other = packet(0, {3});
    auto path3 = route.get_path(0, 3).second;
    require(model.get_latency(queues, *other, path3, 100).first.at(3) == 21,
            "shared output must add three cycles of waiting");
    auto south = packet(0, {8});
    require(model.get_latency(queues, *south, route.get_path(0, 8).second, 100).first.at(8) == 6,
            "independent output must not wait");
    require(model.get_latency(queues, *other, path3, 1000).first.at(3) == 18,
            "expired reservations must not delay later injection");
    auto bigger = packet(0, {1}, 16);
    require(model.get_latency(queues, *bigger, route.get_path(0, 1).second, 1000).first.at(1) == 7,
            "packet size must use original service formula");
    auto reverse = route.get_path(9, 0).second.at(0);
    require(reverse.at(0).curr_id == 9 && reverse.at(0).dir == DIR::W &&
            reverse.at(1).curr_id == 8 && reverse.at(1).dir == DIR::N, "west/north output indices");
}

int sc_main(int argc, char** argv) {
    try {
        formulas();
        const int period_ns = argc > 1 ? std::stoi(argv[1]) : 1;
        const sc_time period(period_ns, SC_NS);
        sc_clock clk("clk", period);
        using Ptr = LLM_SIM_NOC::PacketPtr_t<float>;
        sc_vector<sc_fifo<Ptr>> inputs("inputs", LLM_SIM_NOC::NODE_NUM);
        sc_vector<fifo<Ptr>> outputs("outputs");
        outputs.init(LLM_SIM_NOC::NODE_NUM, [](const char* name, size_t) {
            return new fifo<Ptr>(name, true, 1);
        });
        NoCSim<float> noc("noc");
        noc.clk(clk);
        for (int i = 0; i < LLM_SIM_NOC::NODE_NUM; ++i) {
            noc.in_ports[i](inputs[i]);
            noc.out_fifos[i](outputs[i]);
        }
        sc_start(period * 10);
        auto transfer = [&]() {
            const auto start = sc_time_stamp();
            auto p = packet(0, {1});
            require(inputs[0].nb_write(p), "inject");
            for (int i = 0; i < 100; ++i) {
                sc_start(period);
                Ptr got;
                if (outputs[1].nb_read(got)) {
                    require(got == p, "payload identity");
                    return (sc_time_stamp() - start) / period;
                }
            }
            throw std::runtime_error("transfer timeout");
        };
        const double early = transfer();
        sc_start(period * 1000);
        const double late = transfer();
        require(early == late, "latency must not depend on absolute time");
        require(early == 8, "one capture edge, one launch edge, six transport cycles");
        // Block ejection: packet must stay in flight until FIFO has space.
        sc_start(period * 10);
        auto blocker = packet(2, {1});
        require(outputs[1].nb_write(blocker), "fill ejection fifo");
        auto pending = packet(0, {1});
        require(inputs[0].nb_write(pending), "inject blocked packet");
        sc_start(period * 30);
        require(!noc.idle(), "blocked delivery must remain in flight");
        Ptr got;
        require(outputs[1].nb_read(got) && got == blocker, "blocker preserved");
        sc_start(period * 3);
        require(outputs[1].nb_read(got) && got == pending, "retry delivers original packet");
        sc_start(period * 3);
        require(noc.idle() && outputs[1].empty(), "no duplicate delivery");
        std::cout << "PASS period=" << period_ns << " ns, delivery=" << early
                  << " cycles (" << early * period_ns << " ns)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
