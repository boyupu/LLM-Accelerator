#include "DRAMSim/DataManager.h"

template <typename T>
DataManager<T>::DataManager(const bool test_mode, const std::string& file_path): 
test_mode_(test_mode), file_path_(file_path)
{
    
}

template <typename T>
std::vector<T> DataManager<T>::pick_data() {
    // for testing purpose, we can just return a vector with fixed values
    std::vector<T> data;
    for(int i=0; i<16; i++) {
        data.push_back(static_cast<T>(i));
    }
    return data;
}


template class DataManager<int>;
template class DataManager<float>;