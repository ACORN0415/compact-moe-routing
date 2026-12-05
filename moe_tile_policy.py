"""Conservative tile selection for a measured INT8 MoE shape."""

SMALL_INT8_TILE = dict(BLOCK_M=16, BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=2, GROUP_M=1)
MEDIUM_INT8_TILE = {**SMALL_INT8_TILE, "BLOCK_M": 32}


def select_int8_tile(device_name, tokens, experts, hidden, intermediate, top_k):
    """Select a 3080/4090 tile for the measured shape, or preserve the default."""
    if (device_name not in ("NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 4090")
            or (experts, hidden, intermediate) != (32, 512, 1024)
            or not 32 <= tokens <= 1024 or top_k not in (2, 4)):
        return None
    return dict(SMALL_INT8_TILE if tokens <= 256 else MEDIUM_INT8_TILE)
