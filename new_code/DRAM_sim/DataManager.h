#ifndef LLM_SIM_DATA_MANGER_H
#define LLM_SIM_DATA_MANGER_H

#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <systemc.h>

template <typename T>
class DataManager {
    public:
        DataManager(const bool test_mode = true, const std::string& file_path = "");
        // helper functions
        void write_data(const std::string& addr, const std::vector<T>& data);
        std::vector<T> read_data(const std::string& addr);
    private:
        bool test_mode_;
        std::string file_path_;
        std::unordered_map<std::string, std::vector<T>> data_storage_;
        std::vector<T> pick_data();

};

#endif // LLM_SIM_DATA_MANGER_H