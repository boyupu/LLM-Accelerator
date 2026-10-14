#include "DRAM_sim/DataManager.h"
#include <stdexcept>

template <typename T>
std::vector<uint16_t> DataManager<T>::read_bf16(const LLM_SIM_DRAM::DRAMAddrPtr_t& addr) {
    if (!addr || !addr->size_bytes || addr->size_bytes % 2 || addr->offset_bytes % 2)
        throw std::invalid_argument("Invalid packed BF16 address");
    std::lock_guard<std::mutex> file_lk(get_file_mutex(addr->file_path));
    std::ifstream file(addr->file_path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open BF16 tensor " + addr->file_path);
    file.seekg(addr->offset_bytes);
    std::vector<uint16_t> result(addr->size_bytes / 2);
    // Explicit little-endian decoding matches the generated file on any host.
    for (auto& value : result) {
        unsigned char bytes[2];
        if (!file.read(reinterpret_cast<char*>(bytes), 2)) throw std::runtime_error("Short BF16 tensor read");
        value = static_cast<uint16_t>(bytes[0]) | (static_cast<uint16_t>(bytes[1]) << 8);
    }
    return result;
}

template <typename T>
DataManager<T>::DataManager() {}

// ---------------------------------------------------------------------------
// Private: per-file mutex registry
// ---------------------------------------------------------------------------
// Entries are only ever inserted, never erased, so the reference returned here
// remains valid for the lifetime of the DataManager.
template <typename T>
std::mutex& DataManager<T>::get_file_mutex(const std::string& path) {
    std::lock_guard<std::mutex> map_lk(map_mutex_);
    auto it = file_mutexes_.find(path);
    if (it == file_mutexes_.end()) {
        auto [ins, _] = file_mutexes_.emplace(path, std::make_unique<std::mutex>());
        return *ins->second;
    }
    return *it->second;
}

// ---------------------------------------------------------------------------
// read_data
//   Opens the bin file, seeks to offset_bytes, reads size_bytes of raw data,
//   and returns the contents as vector<T>.
//   Concurrent reads to different files execute in parallel.
//   Concurrent accesses (read or write) to the same file are serialised.
// ---------------------------------------------------------------------------
template <typename T>
std::vector<T> DataManager<T>::read_data(const LLM_SIM_DRAM::DRAMAddrPtr_t& addr_ptr) {
    const std::string&  path   = addr_ptr->file_path;
    const uint64_t      offset = addr_ptr->offset_bytes;
    const uint64_t      size   = addr_ptr->size_bytes;

    if (size == 0) return {};

    std::lock_guard<std::mutex> file_lk(get_file_mutex(path));

    std::ifstream fin(path, std::ios::in | std::ios::binary);
    if (!fin.is_open()) {
        std::cerr << "[DataManager] read_data: cannot open file: " << path << std::endl;
        return {};
    }

    fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!fin) {
        std::cerr << "[DataManager] read_data: seekg failed: " << path
                  << " offset=" << offset << std::endl;
        return {};
    }

    const std::size_t n_elems = size / sizeof(T);
    std::vector<T> data(n_elems);
    fin.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
    if (!fin) {
        std::cerr << "[DataManager] read_data: read failed: " << path
                  << " offset=" << offset << " size=" << size << std::endl;
        return {};
    }

    return data;
}

// ---------------------------------------------------------------------------
// write_data
//   Seeks to offset_bytes in the bin file and overwrites size bytes in-place.
//   If the file does not exist it is created first.
//   All accesses to the same file are serialised through a per-file mutex.
// ---------------------------------------------------------------------------
template <typename T>
void DataManager<T>::write_data(const LLM_SIM_DRAM::DRAMAddrPtr_t& addr_ptr, const std::vector<T>& data) {
    if (data.empty()) return;

    const std::string& path   = addr_ptr->file_path;
    const uint64_t     offset = addr_ptr->offset_bytes;

    std::lock_guard<std::mutex> file_lk(get_file_mutex(path));

    // Try to open an existing file for random read+write.
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!f.is_open()) {
        // File does not exist: create it, then re-open for read+write.
        { std::ofstream tmp(path, std::ios::out | std::ios::binary); }
        f.open(path, std::ios::in | std::ios::out | std::ios::binary);
    }
    if (!f.is_open()) {
        std::cerr << "[DataManager] write_data: cannot open file: " << path << std::endl;
        return;
    }

    f.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!f) {
        std::cerr << "[DataManager] write_data: seekp failed: " << path
                  << " offset=" << offset << std::endl;
        return;
    }

    const uint64_t write_bytes = static_cast<uint64_t>(data.size()) * sizeof(T);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(write_bytes));
    if (!f) {
        std::cerr << "[DataManager] write_data: write failed: " << path
                  << " offset=" << offset << " bytes=" << write_bytes << std::endl;
        return;
    }

    f.flush();
}

template class DataManager<int>;
template class DataManager<float>;
// warning: both of them are 32 bits
// So if you want to design your own data type... you probably need to take care of data accessing carefully my friend
