"""Call FP16 cuBLAS pointer-array GEMV without packing read-only operands."""

import ctypes
from functools import cache
from importlib.util import find_spec
from pathlib import Path

import torch


@cache
def _native():
    package = find_spec("nvidia.cublas")
    libraries = [Path(path, "lib", "libcublas.so.12") for path in package.submodule_search_locations] if package else []
    installed = next((path for path in libraries if path.is_file()), "libcublas.so.12")
    cublas = ctypes.CDLL(str(installed))
    gemv = cublas.cublasHSHgemvBatched
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    gemv.argtypes = [pointer, integer, integer, integer, pointer, pointer, integer,
                     pointer, integer, pointer, pointer, integer, integer]
    gemv.restype = integer
    return gemv


class FixedGemvBatch:
    """Keep independent operand pointers fixed throughout a captured Graph."""

    def __init__(self, weights, inputs):
        self.weights, self.inputs = tuple(weights), tuple(inputs)
        if len(self.weights) != len(self.inputs) or not self.inputs:
            raise ValueError("Provide every input and its matrix")
        first = self.weights[0]
        self.output_width, self.input_width = first.shape
        if any(weight.shape != first.shape or weight.device != first.device or
               weight.dtype != torch.float16 or not weight.is_contiguous()
               for weight in self.weights):
            raise ValueError("Use same-shape contiguous FP16 matrices on the same GPU")
        if any(item.shape != (1, 1, self.input_width) or item.device != first.device or
               item.dtype != torch.float16 or not item.is_contiguous() for item in self.inputs):
            raise ValueError("Use original contiguous one-token FP16 inputs")
        self.output = torch.empty((len(self.inputs), 1, self.output_width), dtype=first.dtype, device=first.device)
        self.pointers = torch.tensor([[tensor.data_ptr() for tensor in group]
                                      for group in (self.weights, self.inputs, self.output)],
                                     dtype=torch.int64, device=first.device)
        self.matrix_pointers, self.input_pointers, self.output_pointers = (
            table.data_ptr() for table in self.pointers)
        self.alpha, self.beta = ctypes.c_float(1.), ctypes.c_float(0.)

    def __call__(self):
        # Row-major [out, in] is column-major [in, out] before transposition.
        status = _native()(torch.cuda.current_blas_handle(), 1, self.input_width, self.output_width,
                           ctypes.byref(self.alpha), self.matrix_pointers, self.input_width,
                           self.input_pointers, 1, ctypes.byref(self.beta), self.output_pointers, 1,
                           len(self.inputs))
        if status:
            raise RuntimeError(f"cublasHSHgemvBatched returned {status}")
        return self.output
