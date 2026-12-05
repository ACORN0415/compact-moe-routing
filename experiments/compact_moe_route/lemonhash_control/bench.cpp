#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <LeMonHash.hpp>
#include <bucket_mapping/LinearBucketMapper.hpp>
#include <bucket_mapping/SuccinctPGMBucketMapper.hpp>

using Clock = std::chrono::steady_clock;

double microseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

template<class Mapper>
void replay(const std::vector<uint8_t>& ids, std::size_t experts,
            std::size_t top_k, const char* method) {
    const auto prepare_start = Clock::now();
    const std::size_t tokens = ids.size() / top_k;
    // Expert-major composite keys represent stable rows because each expert
    // occurs at most once for each token. Zero is reserved outside this key set.
    auto key = [&](std::size_t slot) {
        return 1 + static_cast<uint64_t>(ids[slot]) * tokens + slot / top_k;
    };
    std::vector<uint64_t> ordered(ids.size());
    for (std::size_t slot = 0; slot < ids.size(); ++slot) {
        ordered[slot] = key(slot);
    }
    std::sort(ordered.begin(), ordered.end());
    if (std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end()) {
        throw std::runtime_error("Expected distinct experts for each token");
    }
    const double sort_us = microseconds_since(prepare_start);
    const auto build_start = Clock::now();
    lemonhash::LeMonHash<Mapper> hash(ordered);
    const double build_us = microseconds_since(build_start);

    for (std::size_t row = 0; row < ordered.size(); ++row) {
        if (hash(ordered[row]) != row) {
            throw std::runtime_error("Hash does not reproduce the sorted rank");
        }
    }
    std::vector<uint32_t> by_slot(ids.size());
    std::vector<uint32_t> by_expert_row(ids.size());
    std::array<double, 9> rank_samples;
    std::array<double, 9> select_samples;
    for (std::size_t sample = 0; sample < rank_samples.size(); ++sample) {
        auto rank_start = Clock::now();
        for (std::size_t slot = 0; slot < ids.size(); ++slot) {
            by_slot[slot] = hash(key(slot));
        }
        rank_samples[sample] = microseconds_since(rank_start);
        auto select_start = Clock::now();
        for (std::size_t slot = 0; slot < ids.size(); ++slot) {
            by_expert_row[hash(key(slot))] = slot / top_k;
        }
        select_samples[sample] = microseconds_since(select_start);
    }
    for (std::size_t slot = 0; slot < ids.size(); ++slot) {
        const auto row = by_slot[slot];
        if (row >= ordered.size() || ordered[row] != key(slot) || by_expert_row[row] != slot / top_k) {
            throw std::runtime_error("Rank or gather map differs from stable sort");
        }
    }
    std::sort(rank_samples.begin(), rank_samples.end());
    std::sort(select_samples.begin(), select_samples.end());
    const auto index_bytes = (hash.spaceBits(false) + 7) / 8;
    const auto resident = index_bytes + ids.size() + experts * sizeof(uint32_t);
    std::cout << method << ',' << index_bytes << ',' << resident << ',' << sort_us << ','
              << build_us << ',' << select_samples[select_samples.size() / 2] << ','
              << rank_samples[rank_samples.size() / 2] << ",True\n";
}

int main(int argc, char** argv) {
    if (argc != 4) {
        throw std::runtime_error("Usage: moe_lemonhash EXPERT_IDS EXPERTS TOP_K");
    }
    std::ifstream input(argv[1], std::ios::binary);
    const std::vector<uint8_t> ids{std::istreambuf_iterator<char>(input), {}};
    const auto experts = std::stoul(argv[2]);
    const auto top_k = std::stoul(argv[3]);
    if (ids.empty() || experts < 2 || experts > 256 || top_k == 0 || top_k > experts
        || ids.size() % top_k != 0 || *std::max_element(ids.begin(), ids.end()) >= experts) {
        throw std::runtime_error("Invalid uint8 expert IDs or MoE shape");
    }
    replay<lemonhash::LinearBucketMapper>(ids, experts, top_k, "lemonhash_linear");
    replay<lemonhash::SuccinctPGMBucketMapper<>>(ids, experts, top_k, "lemonhash_pgm");
}
