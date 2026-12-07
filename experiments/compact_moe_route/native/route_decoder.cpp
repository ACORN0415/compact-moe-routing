// Decoder for segmented_coder.py streams; measures decode throughput.
//
// Input file (little endian), written by segmented_decoder_bench.py:
//   int32 experts, history, top_k, tokens, segment, segments
//   float64 weight, float64 rates[experts * (history + 1)]
//   int32 order[experts]   experts sorted by (-rates[e][0], e)
//   int32 stream_bytes[segments], then the streams back to back
//   int32 expected[tokens * top_k]   ascending expert ids
// Usage: route_decoder FILE THREADS REPEATS
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kTop = 1u << 24;
constexpr int kBits = 12;

struct Decoder {
  const uint8_t* data;
  size_t size, pos = 1;
  uint32_t range = 0xFFFFFFFFu, code = 0;
  Decoder(const uint8_t* d, size_t n) : data(d), size(n) {
    for (int i = 0; i < 4; ++i) code = (code << 8) | next();
  }
  uint32_t next() { return pos < size ? data[pos++] : (pos++, 0u); }
  int bit(uint32_t p1) {
    const uint32_t bound = (range >> kBits) * p1;
    int b;
    if (code < bound) {
      range = bound;
      b = 1;
    } else {
      code -= bound;
      range -= bound;
      b = 0;
    }
    while (range < kTop) {
      range <<= 8;
      code = (code << 8) | next();
    }
    return b;
  }
};

struct Model {
  int experts, history, top_k;
  double weight;
  std::vector<double> rates;
  std::vector<int> order;
};

void decode_segment(const Model& m, const uint8_t* data, size_t size, int tokens, int32_t* out) {
  const int states = m.history + 1;
  std::vector<int> seen(m.experts * states, 0), hits(m.experts * states, 0), recent(m.experts, 0);
  std::vector<int> visit(m.experts), bucket_start(states + 1);
  std::vector<char> found(m.experts);
  Decoder dec(data, size);
  for (int t = 0; t < tokens; ++t) {
    // Counting sort of the static prior order into recency buckets, highest
    // recency first: the visit order of the encoder.
    std::fill(bucket_start.begin(), bucket_start.end(), 0);
    for (int e = 0; e < m.experts; ++e) bucket_start[m.history - recent[e] + 1]++;
    for (int b = 0; b < states; ++b) bucket_start[b + 1] += bucket_start[b];
    for (int j = 0; j < m.experts; ++j) {
      const int e = m.order[j];
      visit[bucket_start[m.history - recent[e]]++] = e;
    }
    std::fill(found.begin(), found.end(), 0);
    int count = 0;
    for (int position = 0; position < m.experts; ++position) {
      if (count == m.top_k) break;
      if (m.experts - position == m.top_k - count) {
        for (int j = position; j < m.experts; ++j) found[visit[j]] = 1;
        break;
      }
      const int e = visit[position];
      const int s = e * states + recent[e];
      double p = (hits[s] + m.weight * m.rates[s]) / (seen[s] + m.weight) * (1 << kBits);
      uint32_t p1 = static_cast<uint32_t>(static_cast<int64_t>(p));
      p1 = std::min<uint32_t>(std::max<uint32_t>(p1, 1), (1u << kBits) - 1);
      const int b = dec.bit(p1);
      found[e] = static_cast<char>(found[e] | b);
      count += b;
      ++seen[s];
      hits[s] += b;
    }
    int k = 0;
    for (int e = 0; e < m.experts; ++e)
      if (found[e]) out[t * m.top_k + k++] = e;
    // Slide the recency window: add this token, drop the one `history` back.
    for (int i = 0; i < m.top_k; ++i) recent[out[t * m.top_k + i]]++;
    if (t >= m.history)
      for (int i = 0; i < m.top_k; ++i) recent[out[(t - m.history) * m.top_k + i]]--;
  }
}

void read_exact(void* dst, size_t size, size_t count, FILE* f) {
  if (std::fread(dst, size, count, f) != count) {
    std::fprintf(stderr, "short read\n");
    std::exit(2);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  FILE* f = std::fopen(argv[1], "rb");
  int32_t hdr[6];
  read_exact(hdr, 4, 6, f);
  Model m{hdr[0], hdr[1], hdr[2], 0.0, {}, {}};
  const int tokens = hdr[3], segment = hdr[4], segments = hdr[5];
  read_exact(&m.weight, 8, 1, f);
  m.rates.resize(m.experts * (m.history + 1));
  read_exact(m.rates.data(), 8, m.rates.size(), f);
  m.order.resize(m.experts);
  read_exact(m.order.data(), 4, m.experts, f);
  std::vector<int32_t> lengths(segments);
  read_exact(lengths.data(), 4, segments, f);
  std::vector<size_t> starts(segments + 1, 0);
  for (int i = 0; i < segments; ++i) starts[i + 1] = starts[i] + lengths[i];
  std::vector<uint8_t> blob(starts[segments]);
  read_exact(blob.data(), 1, blob.size(), f);
  std::vector<int32_t> expected(static_cast<size_t>(tokens) * m.top_k);
  read_exact(expected.data(), 4, expected.size(), f);
  std::fclose(f);

  const int threads = std::atoi(argv[2]), repeats = std::atoi(argv[3]);
  std::vector<int32_t> out(expected.size());
  double best = 1e30;
  for (int r = 0; r < repeats; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; ++w) {
      pool.emplace_back([&, w] {
        for (int s = w; s < segments; s += threads) {
          const int first = s * segment, n = std::min(segment, tokens - first);
          decode_segment(m, blob.data() + starts[s], lengths[s], n, out.data() + static_cast<size_t>(first) * m.top_k);
        }
      });
    }
    for (auto& t : pool) t.join();
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  const bool ok = out == expected;
  std::printf("{\"threads\": %d, \"lossless\": %s, \"seconds\": %.6f, \"tokens_per_second\": %.1f}\n", threads,
              ok ? "true" : "false", best, tokens / best);
  return ok ? 0 : 1;
}
