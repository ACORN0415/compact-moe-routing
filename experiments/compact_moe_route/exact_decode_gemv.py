"""Call the exact Ada decode reduction from the serving benchmark."""

import ctypes

import torch


LANES = {(1024, 1024): 32, (512, 1024): 32, (1536, 1536): 16,
         (512, 1536): 32, (2048, 2048): 16,
         (50304, 2048): 16, (49155, 1024): 8, (49155, 1536): 8}


class DecodeProjections:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library.resolve()))
        self.launch = self.library.launch_exact_decode_gemv
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        self.launch.argtypes = [pointer] * 4 + [integer] * 6 + [pointer]
        self.launch.restype = integer

    def apply(self, weight, inputs, pointers, output, rows, per_block):
        width, hidden = weight.shape
        if not (weight.is_cuda and weight.is_contiguous() and weight.dtype == torch.float16 and
                output.device == weight.device and output.is_contiguous() and output.dtype == torch.float16 and
                output.shape == (output.shape[0], 1, width)):
            raise ValueError("Use contiguous FP16 weights and output on one CUDA device")
        if (inputs is None) == (pointers is None):
            raise ValueError("Provide one input representation")
        if inputs is not None and (
            inputs.device != weight.device or inputs.dtype != torch.float16 or not inputs.is_contiguous() or
            inputs.shape != (output.shape[0], 1, hidden)
        ):
            raise ValueError("Use contiguous [requests, 1, hidden] FP16 inputs")
        if pointers is not None and (
            pointers.device != weight.device or pointers.dtype != torch.int64 or not pointers.is_contiguous() or
            pointers.shape != (output.shape[0],)
        ):
            raise ValueError("Use the benchmark's one-pointer-per-request device table")
        status = self.launch(weight.data_ptr(), 0 if inputs is None else inputs.data_ptr(),
                             0 if pointers is None else pointers.data_ptr(), output.data_ptr(),
                             hidden, width, output.shape[0], rows, LANES[width, hidden], per_block,
                             torch.cuda.current_stream(weight.device).cuda_stream)
        if status:
            raise RuntimeError(f"decode_gemv launch returned CUDA status {status}")
        return output
