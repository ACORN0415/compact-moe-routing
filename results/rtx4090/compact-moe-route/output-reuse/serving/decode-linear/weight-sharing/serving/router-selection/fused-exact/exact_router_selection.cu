#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {

constexpr unsigned FullWarp = 0xffffffffu;
constexpr int SelectedExperts = 8;

__device__ unsigned order_key(float value) {
    const unsigned bits = __float_as_uint(value);
    if (isnan(value)) {
        return UINT32_MAX;
    }
    return bits ^ ((bits & 0x80000000u) ? UINT32_MAX : 0x80000000u);
}

__device__ float greater_value(float left, float right) {
    return left < right ? right : left;
}

__device__ float warp_maximum(float value, int group_width) {
    for (int gap = group_width / 2; gap > 0; gap /= 2) {
        const float peer = __shfl_xor_sync(FullWarp, value, gap, group_width);
        value = greater_value(value, peer);
    }
    return value;
}

__device__ float warp_sum(float value, int group_width) {
    for (int gap = group_width / 2; gap > 0; gap /= 2) {
        value = __fadd_rn(value, __shfl_xor_sync(FullWarp, value, gap, group_width));
    }
    return value;
}

__device__ void normalize_pair(float& first, float& second) {
    const float local_max = first > second ? first : second;
    const float maximum = warp_maximum(local_max, 32);
    const float first_exp = expf(__fsub_rn(first, maximum));
    const float second_exp = expf(__fsub_rn(second, maximum));
    const float sum = warp_sum(__fadd_rn(first_exp, second_exp), 32);
    first = sum == 0.0f ? CUDART_NAN_F : first_exp / sum;
    second = sum == 0.0f ? CUDART_NAN_F : second_exp / sum;
}

__global__ void record_normalization(const __half* logits, float* output) {
    const int slot = blockIdx.x * 64 + threadIdx.x;
    float first = __half2float(logits[slot]);
    float second = __half2float(logits[slot + 32]);
    normalize_pair(first, second);
    output[slot] = first;
    output[slot + 32] = second;
}

__device__ unsigned kth_key(unsigned lower, unsigned upper) {
    int remaining = SelectedExperts;
    while (true) {
        const unsigned maximum = __reduce_max_sync(FullWarp, max(lower, upper));
        const bool lower_equal = lower == maximum;
        const bool upper_equal = upper == maximum;
        const int quantity = __popc(__ballot_sync(FullWarp, lower_equal)) +
                             __popc(__ballot_sync(FullWarp, upper_equal));
        remaining -= quantity;
        if (remaining <= 0) {
            return maximum;
        }
        lower = lower_equal ? 0 : lower;
        upper = upper_equal ? 0 : upper;
    }
}

__device__ void place_selected(float first, float second, unsigned first_key, unsigned second_key,
                              unsigned threshold, int lane, float* scores, int* slots) {
    const unsigned before_lane = (1u << lane) - 1u;
    const unsigned greater_first = __ballot_sync(FullWarp, first_key > threshold);
    const unsigned greater_second = __ballot_sync(FullWarp, second_key > threshold);
    const unsigned equal_first = __ballot_sync(FullWarp, first_key == threshold);
    const unsigned equal_second = __ballot_sync(FullWarp, second_key == threshold);
    const int greater_first_count = __popc(greater_first);
    const int strictly_greater = greater_first_count + __popc(greater_second);
    if (first_key > threshold) {
        const int destination = __popc(greater_first & before_lane);
        scores[destination] = first;
        slots[destination] = lane;
    } else if (first_key == threshold) {
        const int destination = strictly_greater + __popc(equal_first & before_lane);
        if (destination < SelectedExperts) {
            scores[destination] = first;
            slots[destination] = lane;
        }
    }
    if (second_key > threshold) {
        const int destination = greater_first_count + __popc(greater_second & before_lane);
        scores[destination] = second;
        slots[destination] = lane + 32;
    } else if (second_key == threshold) {
        const int destination = strictly_greater + __popc(equal_first) + __popc(equal_second & before_lane);
        if (destination < SelectedExperts) {
            scores[destination] = second;
            slots[destination] = lane + 32;
        }
    }
}

template<bool ShortNetwork>
__device__ void order_slots(float& value, int& expert, int lane) {
    // The pinned PyTorch small sort networks have 32 positions and track padding.
    constexpr unsigned Mask = ShortNetwork ? 0xffu : FullWarp;
    if constexpr (ShortNetwork) {
        if (lane >= SelectedExperts) {
            return;
        }
    }
    #pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
        #pragma unroll
        for (int gap = width / 2; gap > 0; gap /= 2) {
            // Comparisons across padding leave the eight valid positions unchanged.
            if (ShortNetwork && gap >= SelectedExperts) {
                continue;
            }
            const float peer_value = __shfl_xor_sync(Mask, value, gap);
            const int peer_expert = __shfl_xor_sync(Mask, expert, gap);
            const bool lower_position = (lane & gap) == 0;
            const float left = lower_position ? value : peer_value;
            const float right = lower_position ? peer_value : value;
            const bool left_valid = (lower_position ? expert : peer_expert) >= 0;
            const bool right_valid = (lower_position ? peer_expert : expert) >= 0;
            const bool left_greater = (isnan(left) && !isnan(right)) || left > right;
            const bool keep_left = (left_valid && left_greater) || !right_valid;
            const bool reverse = (lane & width) != 0;
            if (keep_left == reverse) {
                value = peer_value;
                expert = peer_expert;
            }
        }
    }
}

template<bool Granite, bool ShortNetwork>
__global__ void fused_router_select(const __half* logits, std::int64_t* routed, __half* weights, int experts) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const float invalid = -CUDART_INF_F;
    float first = __half2float(logits[row * experts + lane]);
    const bool has_second = lane + 32 < experts;
    float second = has_second ? __half2float(logits[row * experts + lane + 32]) : invalid;

    if constexpr (!Granite) {
        normalize_pair(first, second);
    }

    const unsigned first_key = order_key(first);
    const unsigned second_key = has_second ? order_key(second) : 0;
    const unsigned threshold = kth_key(first_key, second_key);
    __shared__ float selected[SelectedExperts];
    __shared__ int selected_slots[SelectedExperts];
    place_selected(first, second, first_key, second_key, threshold, lane, selected, selected_slots);
    __syncwarp();

    float score = lane < SelectedExperts ? selected[lane] : 0.0f;
    int expert = lane < SelectedExperts ? selected_slots[lane] : -1;
    order_slots<ShortNetwork>(score, expert, lane);
    if constexpr (Granite) {
        const float maximum = warp_maximum(score, SelectedExperts);
        const float exponential = expf(__fsub_rn(score, maximum));
        const float sum = warp_sum(exponential, SelectedExperts);
        score = sum == 0.0f ? CUDART_NAN_F : exponential / sum;
    }
    if (lane < SelectedExperts) {
        const int target = row * SelectedExperts + lane;
        routed[target] = expert;
        weights[target] = __float2half_rn(score);
    }
}

}  // namespace

extern "C" int launch_exact_router_selection(const __half* logits, std::int64_t* routed, __half* weights,
                                             int batch, int experts, int granite, int short_network,
                                             cudaStream_t stream) {
    if (batch < 1 || (granite && experts != 32 && experts != 40) || (!granite && experts != 64)) {
        return cudaErrorInvalidValue;
    }
    if (granite) {
        if (short_network) {
            fused_router_select<true, true><<<batch, 32, 0, stream>>>(logits, routed, weights, experts);
        } else {
            fused_router_select<true, false><<<batch, 32, 0, stream>>>(logits, routed, weights, experts);
        }
    } else if (short_network) {
        fused_router_select<false, true><<<batch, 32, 0, stream>>>(logits, routed, weights, experts);
    } else {
        fused_router_select<false, false><<<batch, 32, 0, stream>>>(logits, routed, weights, experts);
    }
    return cudaPeekAtLastError();
}

extern "C" int launch_exact_router_normalization(const __half* logits, float* output, int batch,
                                                 cudaStream_t stream) {
    if (batch < 1) {
        return cudaErrorInvalidValue;
    }
    record_normalization<<<batch, 32, 0, stream>>>(logits, output);
    return cudaPeekAtLastError();
}
