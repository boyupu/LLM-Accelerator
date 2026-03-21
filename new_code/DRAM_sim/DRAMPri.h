#ifndef LLM_SIM_NOC_DRAM_PRI_H
#define LLM_SIM_NOC_DRAM_PRI_H

#include <iostream>
#include <vector>
#include <string>

class DRAMPri {
    public:
        DRAMPri(const std::string& name);
        DRAMPri(const std::string& name, const std::vector<int>& prioty);
        int get_pri(const std::vector<bool>& candidates);
    private:
        const std::string prior_name_; // priorty strategy name
        const std::vector<int> prioty_;
        // strategy functions
        int fix_priority(const std::vector<bool>& candidates) const ;
        int round_robin(const std::vector<bool>& candidates);
        int random_priority(const std::vector<bool>& candidates) const;
        // variables for each priority strategy
        int last_pri_ = -1; // for round robin
};


#endif