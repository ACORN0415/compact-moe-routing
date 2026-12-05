"""Check graph-selected FC1 and FC2 scratch against independent fixed-buffer outputs."""

import torch

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_model_peak_budget import full_route_donor
from experiments.compact_moe_route.workspace_output import workspace_sizes


@torch.inference_mode()
def main():
    torch.manual_seed(27)
    rows, hidden, intermediate, experts, top_k, panel = 65, 192, 64, 16, 8, 80
    a = torch.randn((rows, hidden), device="cuda", dtype=torch.float16)
    ids = torch.arange(top_k, device="cuda").expand(rows, -1).contiguous()
    probs = torch.softmax(torch.randn((rows, top_k), device="cuda"), -1)
    weights = (a.new_empty((experts, hidden, intermediate * 2)).normal_(std=0.125),
               a.new_empty((experts, intermediate, hidden)).normal_(std=0.125))
    slots, guard, sentinel = 3, 256, -17
    size = sum(workspace_sizes(rows, top_k, intermediate, panel))
    storage = a.new_full((slots, size + 2 * guard), sentinel)
    work = torch.empty_like(a)
    slot = torch.zeros((), device="cuda", dtype=torch.int32)
    scratch = storage[0, guard:-guard]
    indexed_scratch = slot, slots, storage.stride(0)

    def project():
        work.copy_(a)
        return full_route_donor(work, ids, probs, weights, panel, 16, scratch=scratch, pack_workspace=True,
                                indexed_scratch=indexed_scratch)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            project()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = project()
    with torch.cuda.stream(stream):
        for index, shift in ((0, 0), (2, 3), (1, 4), (0, -7), (-1, 0), (3, 0)):
            ids.copy_((ids + shift) % experts)
            storage.fill_(sentinel)
            slot.fill_(index)
            graph.replay()
            if 0 <= index < slots:
                expected = full_route_donor(a.clone(), ids, probs, weights, panel, 16, pack_workspace=True)
                assert_bitwise_equal(result, expected)
            else:
                assert_bitwise_equal(result, a)
            for i, backing in enumerate(storage):
                assert torch.all(backing[:guard] == sentinel) and torch.all(backing[-guard:] == sentinel)
                changed = torch.any(backing[guard:-guard] != sentinel).item()
                assert changed == (i == index)
    stream.synchronize()
    print("Indexed expert scratch exactly matches fixed scratch and preserves all unselected slots and guards")


if __name__ == "__main__":
    main()
