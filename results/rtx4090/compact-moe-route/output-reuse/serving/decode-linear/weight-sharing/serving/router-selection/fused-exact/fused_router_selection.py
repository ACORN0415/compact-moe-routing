"""Launch the standalone exact CUDA router selector."""

import ctypes

import torch


_MAX_INT32 = (1 << 31) - 1


class Selector:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path.resolve()))
        self.launch = self.library.launch_exact_router_selection
        self.normalize = self.library.launch_exact_router_normalization
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        self.launch.argtypes = [pointer] * 3 + [integer] * 4 + [pointer]
        self.normalize.argtypes = [pointer, pointer, integer, pointer]
        self.launch.restype = self.normalize.restype = integer

    def __call__(self, scores, granite, compact):
        if scores.ndim != 2 or not scores.is_cuda or scores.dtype != torch.float16 or not scores.is_contiguous():
            raise ValueError("Use a contiguous matrix of CUDA FP16 routing scores")
        count, experts = scores.shape
        if experts not in ((32, 40) if granite else (64,)) or not 0 < count <= _MAX_INT32 // experts:
            raise ValueError("Unsupported expert or row count for the CUDA selector")
        ids = scores.new_empty((count, 8), dtype=torch.long)
        probabilities = scores.new_empty(ids.shape)
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        status = self.launch(scores.data_ptr(), ids.data_ptr(), probabilities.data_ptr(),
                             count, experts, int(granite), int(compact), stream)
        if status:
            raise RuntimeError(f"Fused selector launch failed with CUDA status {status}")
        return ids, probabilities

    def normalized(self, scores):
        if (scores.ndim != 2 or scores.shape[1] != 64 or not scores.is_cuda
                or scores.dtype != torch.float16 or not scores.is_contiguous()):
            raise ValueError("Use a contiguous matrix of OLMoE's 64-expert CUDA FP16 scores")
        if not 0 < len(scores) <= _MAX_INT32 // scores.shape[1]:
            raise ValueError("Unsupported row count for the CUDA normalization probe")
        output = scores.new_empty(scores.shape, dtype=torch.float32)
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        status = self.normalize(scores.data_ptr(), output.data_ptr(), len(scores), stream)
        if status:
            raise RuntimeError(f"Normalization probe failed with CUDA status {status}")
        return output
