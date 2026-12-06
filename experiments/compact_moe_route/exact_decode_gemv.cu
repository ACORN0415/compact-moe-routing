#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

template<int Rows, int Lanes, int Outputs>
__global__ void decode_gemv(const __half* weights, const __half* inputs,
                            const uintptr_t* input_pointers, __half* output,
                            int input_width, int output_width, int batch) {
    const int lane = threadIdx.x % Lanes;
    const int output_col = blockIdx.x * Outputs + threadIdx.x / Lanes;
    const bool valid = output_col < output_width;
    const unsigned mask = __ballot_sync(0xffffffffu, valid);
    if (!valid) {
        return;
    }
    const int first_row = blockIdx.y * Rows;
    const __half* row_inputs[Rows];
    float accumulators[Rows] = {};

    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        const int index = first_row + row;
        row_inputs[row] = index >= batch ? nullptr : (input_pointers == nullptr
            ? inputs + index * input_width
            : reinterpret_cast<const __half*>(input_pointers[index]));
    }

    const __half* coefficients = weights + output_col * input_width;
    #pragma unroll 4
    for (int k = lane; k < input_width; k += Lanes) {
        const float coefficient = __half2float(coefficients[k]);
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            if (row_inputs[row] != nullptr) {
                accumulators[row] = __fmaf_rn(coefficient, __half2float(row_inputs[row][k]), accumulators[row]);
            }
        }
    }
    #pragma unroll
    for (int distance = Lanes / 2; distance > 0; distance /= 2) {
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const float other = __shfl_down_sync(mask, accumulators[row], distance, Lanes);
            accumulators[row] = __fadd_rn(accumulators[row], other);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            if (first_row + row < batch) {
                output[(first_row + row) * output_width + output_col] = __float2half_rn(accumulators[row]);
            }
        }
    }
}

template<int Rows, int Lanes>
void launch(const __half* weights, const __half* inputs, const uintptr_t* input_pointers,
            __half* output, int input_width, int output_width, int batch, int outputs, cudaStream_t stream) {
    const dim3 grid((output_width + outputs - 1) / outputs, (batch + Rows - 1) / Rows);
    if (outputs == 4) {
        decode_gemv<Rows, Lanes, 4><<<grid, Lanes * 4, 0, stream>>>(
            weights, inputs, input_pointers, output, input_width, output_width, batch);
    } else if (outputs == 8) {
        decode_gemv<Rows, Lanes, 8><<<grid, Lanes * 8, 0, stream>>>(
            weights, inputs, input_pointers, output, input_width, output_width, batch);
    } else {
        decode_gemv<Rows, Lanes, 16><<<grid, Lanes * 16, 0, stream>>>(
            weights, inputs, input_pointers, output, input_width, output_width, batch);
    }
}

template<int Rows>
void launch_lanes(const __half* weights, const __half* inputs, const uintptr_t* input_pointers,
                  __half* output, int input_width, int output_width, int batch, int lanes,
                  int outputs, cudaStream_t stream) {
    if (lanes == 8) {
        launch<Rows, 8>(weights, inputs, input_pointers, output, input_width, output_width, batch, outputs, stream);
    } else if (lanes == 16) {
        launch<Rows, 16>(weights, inputs, input_pointers, output, input_width, output_width, batch, outputs, stream);
    } else {
        launch<Rows, 32>(weights, inputs, input_pointers, output, input_width, output_width, batch, outputs, stream);
    }
}

}  // namespace

extern "C" int launch_exact_decode_gemv(
    const __half* weights, const __half* inputs, const uintptr_t* input_pointers, __half* output,
    int input_width, int output_width, int batch, int rows, int lanes, int outputs, cudaStream_t stream) {
    if ((lanes != 8 && lanes != 16 && lanes != 32) || (outputs != 4 && outputs != 8 && outputs != 16) ||
        input_width <= 0 || output_width <= 0 || batch <= 0) {
        return cudaErrorInvalidValue;
    }
    switch (rows) {
        case 1:
            launch_lanes<1>(weights, inputs, input_pointers, output, input_width, output_width, batch, lanes, outputs, stream);
            break;
        case 2:
            launch_lanes<2>(weights, inputs, input_pointers, output, input_width, output_width, batch, lanes, outputs, stream);
            break;
        case 4:
            launch_lanes<4>(weights, inputs, input_pointers, output, input_width, output_width, batch, lanes, outputs, stream);
            break;
        case 8:
            launch_lanes<8>(weights, inputs, input_pointers, output, input_width, output_width, batch, lanes, outputs, stream);
            break;
        default:
            return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
