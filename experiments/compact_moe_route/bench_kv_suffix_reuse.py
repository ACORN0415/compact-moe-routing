"""Use only future heads' unwritten suffix cells during cached-prefix MoE prefill."""

import argparse
from dataclasses import dataclass, replace
from itertools import chain, islice
from math import gcd, lcm
from pathlib import Path
from statistics import median

import torch
import triton
from transformers.cache_utils import Cache

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_decode_workspace import decode_expert, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, decode_step, prefill_digest
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_model_peak_budget import full_route_donor, write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_paged_expert_scratch import planned_route
from experiments.compact_moe_route.bench_serving_hard_cap import digest
from experiments.compact_moe_route.bench_serving_overlap import CapacityKVLayer
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.joint_route import prepare_joint_route
from experiments.compact_moe_route.workspace_output import workspace_sizes


POLICIES = ("borrow", "external_same_chunks", "external_same_paged_chunks", "external_same_scratch")
TAIL_SENTINEL = -1751.0
WINDOWS = (2048, 1024, 768, 512, 384, 256, 192, 128, 96, 64, 48, 32, 16)


@dataclass(frozen=True)
class Window:
    tokens: int
    fc1_pages: int = 0
    fc2_pages: int = 0
    loan_source: str = ""

    @property
    def pages(self):
        return self.fc1_pages + self.fc2_pages


def place_pages(window, next_pages, later_pages, bands):
    if window.pages <= next_pages:
        return "future_tokens"
    if window.pages <= later_pages:
        return "later_layers"
    if bands == "split_operands":
        if window.fc1_pages <= next_pages and window.fc2_pages <= later_pages:
            return "fc1_future"
        if window.fc2_pages <= next_pages and window.fc1_pages <= later_pages:
            return "fc2_future"
    if bands == "two_bands" and window.pages <= next_pages + later_pages:
        return "pooled"
    return None


def plan_suffix(suffix, layers, heads, width, intermediate, top_k, panel, external_elements,
                *, future_tokens=0, bands=None):
    row_alignment = lcm(intermediate, panel)
    current_rows = suffix * width // row_alignment
    next_rows = future_tokens * width // row_alignment
    page_rows = gcd(current_rows, next_rows) if bands else next_rows if future_tokens else current_rows
    page_elements = page_rows * row_alignment
    candidates = tuple(sorted({min(suffix, window) for window in WINDOWS}, reverse=True))
    partitions = [(window, *workspace_sizes(window, top_k, intermediate, panel))
                  for window in candidates]
    fallback = next((Window(window) for window, a, b in partitions if a + b <= external_elements), None)
    if fallback is None:
        raise ValueError("The external scratch limit must fit one fallback window")
    if page_elements == 0:
        return [fallback] * layers, fallback, page_elements
    choices = tuple(Window(window, triton.cdiv(a, page_elements), triton.cdiv(b, page_elements))
                    for window, a, b in partitions)
    head_pages = 2 * heads
    next_pages = layers * head_pages * (future_tokens * width // page_elements) if future_tokens else 0
    plan = []
    for layer in range(layers):
        later_heads = (layers - layer - 1) * head_pages
        if bands:
            current_pages = later_heads * (suffix * width // page_elements)
            placements = ((choice, place_pages(choice, next_pages, current_pages, bands))
                          for choice in choices if choice.tokens > fallback.tokens)
            choice = next((replace(choice, loan_source=source) for choice, source in placements if source), fallback)
        else:
            available = next_pages if future_tokens else later_heads
            choice = next((choice for choice in choices
                           if choice.tokens > fallback.tokens and choice.pages <= available), fallback)
        plan.append(choice)
    return plan, fallback, page_elements


class SuffixBank:
    def __init__(self, backing, prefix, suffix, page_elements, *, future_tokens=0, token_major=False):
        if backing.ndim != 6 or backing.shape[1:3] != (2, 1) or not backing.is_contiguous():
            raise ValueError("Expected a contiguous physical K/V bank")
        logical = backing.transpose(-3, -2) if token_major else backing
        loan_start = prefix + suffix if future_tokens else prefix
        loan_tokens = future_tokens or suffix
        head_dim = logical.shape[-1]
        page_width = head_dim * logical.shape[-3] if token_major else head_dim
        if (min(prefix, suffix) < 1 or future_tokens < 0 or loan_start + loan_tokens > logical.shape[-2]
                or not 0 <= page_elements <= loan_tokens * page_width):
            raise ValueError("The reserved prefix and suffix must fit in the K/V bank")
        self.backing = logical
        self.prefix = prefix
        self.suffix = suffix
        self.future_tokens = future_tokens
        self.head_pages = 2 if token_major else 2 * logical.shape[-3]
        self.cap = logical.shape[-2]
        self.head_dim = head_dim
        stride = self.cap * page_width
        start = loan_start * page_width
        self.pages = backing.view(-1, stride)[:, start:start + page_elements]
        self.page_elements, self.page_stride = page_elements, stride
        count = self.pages.shape[0] if page_elements else 0
        self.ids = torch.arange(count, device=backing.device, dtype=torch.int32)
        self.visible = 0
        self.stream = None

    def start(self):
        self.visible = 0
        self.stream = torch.cuda.current_stream(self.backing.device)
        return Cache(layers=[SuffixLayer(self, index) for index in range(self.backing.shape[0])])

    def check_append(self, index, key, value):
        if (index != self.visible or torch.cuda.current_stream(self.backing.device) != self.stream
                or key.shape != value.shape or key.shape[-2] != self.suffix):
            raise ValueError("Suffix writes must match the planned shape and follow layer order on the owning stream")

    def check_loan(self, index):
        if self.visible != index + 1 or torch.cuda.current_stream(self.backing.device) != self.stream:
            raise ValueError("Borrow only unwritten head suffixes on the owning stream")

    def future(self, index, count):
        self.check_loan(index)
        begin = 0 if self.future_tokens else self.visible * self.head_pages
        end = begin + count
        if end > self.ids.numel():
            raise ValueError("The workspace would extend beyond the planned suffixes")
        return self.ids[begin:end]


class MappedSuffixBank(SuffixBank):
    """Map pages to either future-token columns or the current columns of later layers."""

    def __init__(self, backing, prefix, suffix, page_elements, *, future_tokens, plan):
        super().__init__(backing, prefix, suffix, 0, future_tokens=future_tokens)
        self.pages = backing.view(-1)
        self.page_elements, self.page_stride = page_elements, 1
        layers, heads = backing.shape[0], self.head_pages
        head_stride = self.cap * self.head_dim
        dtype = torch.int32 if backing.numel() <= torch.iinfo(torch.int32).max else torch.int64
        self.layer_ids = []
        if not page_elements:
            return

        def offsets(start, tokens, first_head):
            for head in range(first_head, layers * heads):
                row = head * head_stride + start * self.head_dim
                yield from range(row, row + (tokens * self.head_dim // page_elements) * page_elements, page_elements)

        future = list(offsets(prefix + suffix, future_tokens, 0))
        for index, window in enumerate(plan):
            later = offsets(prefix, suffix, (index + 1) * heads)
            source = window.loan_source
            if source == "future_tokens":
                selected = tuple(future[:window.pages])
            elif source == "later_layers":
                selected = tuple(islice(later, window.pages))
            elif source == "fc1_future":
                selected = (*future[:window.fc1_pages], *islice(later, window.fc2_pages))
            elif source == "fc2_future":
                selected = (*islice(later, window.fc1_pages), *future[:window.fc2_pages])
            else:
                selected = tuple(islice(chain(future, later), window.pages))
            if len(selected) != window.pages:
                raise ValueError("Mapped workspace exceeds the planned write ranges")
            self.layer_ids.append(torch.tensor(selected, device=backing.device, dtype=dtype))

    def future(self, index, count):
        self.check_loan(index)
        ids = self.layer_ids[index]
        if ids.numel() != count:
            raise ValueError("Mapped workspace must match its captured plan")
        return ids


class SuffixLayer(CapacityKVLayer):
    def __init__(self, bank, index):
        super().__init__(bank.cap)
        self.bank, self.index = bank, index
        self.bind_storage(*bank.backing[index])
        self.keys = self.key_storage[..., :bank.prefix, :]
        self.values = self.value_storage[..., :bank.prefix, :]

    def update(self, key, value, *args, **kwargs):
        if self.get_seq_length() != self.bank.prefix:
            raise ValueError("Each layer must append exactly one planned suffix")
        self.bank.check_append(self.index, key, value)
        views = super().update(key, value, *args, **kwargs)
        self.bank.visible += 1
        return views


class SuffixExperts(ExpertPath):
    def __init__(self, model, bank, plan, fallback, block_m, panel, common_elements):
        self.bank, self.plan, self.fallback = bank, plan, fallback
        self.block_m, self.panel = block_m, panel
        self.intermediate = model.config.intermediate_size
        self.top_k = model.config.num_experts_per_tok
        self.index = 0
        self.policy = None
        self.stable_tiled_route = False
        self.external = None
        self.external_ids = None
        self.common_elements = common_elements
        super().__init__(model, False)

    def setup(self, policy):
        self.policy = policy
        pages = max(chunk.pages for chunk in self.plan) if policy == "external_same_paged_chunks" else 0
        if policy == "external_same_paged_chunks" and any(
            chunk.pages and not (chunk.fc1_pages and chunk.fc2_pages) for chunk in self.plan
        ):
            raise ValueError("The all-external paged control requires both operands to be paged")
        page_elements = self.bank.page_elements
        needed = self.common_elements
        if policy == "external_same_chunks":
            needed = max(needed, max(sum(workspace_sizes(chunk.tokens, self.top_k, self.intermediate, self.panel))
                                     for chunk in self.plan))
        self.external = self.bank.backing.new_empty(max(needed, pages * page_elements))
        self.external_ids = torch.arange(pages, device=self.external.device, dtype=torch.int32)

    def make_forward(self, experts):
        index = self.index
        self.index += 1
        weights = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)

        def forward(a, ids, probs):
            if self.policy is None:
                return decode_expert(a, ids, probs, weights, self.block_m, "mixed", False)
            chunk = self.fallback if self.policy == "external_same_scratch" else self.plan[index]
            paged = bool(chunk.pages) and self.policy in ("borrow", "external_same_paged_chunks")
            if paged:
                if self.policy == "borrow":
                    pages = self.bank.future(index, chunk.pages)
                    workspace = self.bank.pages
                    stride = self.bank.page_stride
                else:
                    pages = self.external_ids[:chunk.pages]
                    workspace = self.external[:self.external_ids.numel() * self.bank.page_elements]
                    workspace = workspace.view(self.external_ids.numel(), self.bank.page_elements)
                    stride = self.bank.page_elements
            for start in range(0, a.shape[0], chunk.tokens):
                stop = min(start + chunk.tokens, a.shape[0])
                x, selected, scores = a[start:stop], ids[start:stop], probs[start:stop]
                route = None
                if self.stable_tiled_route and selected.numel() > 512:
                    route = prepare_joint_route(selected, selected[:0], weights[0].shape[0])
                if paged:
                    activation = workspace if chunk.fc1_pages else self.external
                    panel = workspace if chunk.fc2_pages else self.external
                    planned_route(x, selected, scores, weights, x, activation, panel, self.panel, self.block_m,
                                  page_elements=self.bank.page_elements,
                                  activation_pages=pages[:chunk.fc1_pages] if chunk.fc1_pages else None,
                                  panel_pages=pages[chunk.fc1_pages:] if chunk.fc2_pages else None,
                                  page_stride=stride, route=route)
                else:
                    full_route_donor(x, selected, scores, weights, self.panel, self.block_m, scratch=self.external, route=route)
            return a

        return forward


def snapshot_prefix(model, prompt):
    state, _ = prefill(model, prompt)
    return tuple((layer.keys.cpu(), layer.values.cpu()) for layer in state.cache.layers)


def restore_prefix(bank, saved):
    prefix, end = bank.prefix, bank.prefix + bank.suffix
    for layer, (key, value) in zip(bank.backing, saved, strict=True):
        layer[0, ..., :prefix, :].copy_(key)
        layer[1, ..., :prefix, :].copy_(value)
    bank.backing[..., prefix:end, :].fill_(float("nan"))
    bank.backing[..., end:, :].fill_(TAIL_SENTINEL)


def exact_replay(model, bank, output):
    length = bank.prefix + bank.suffix
    state = Cohort(output.argmax(dim=-1), bind_cache(bank.backing, length))
    hashes = [prefill_digest(state, output)]
    hashes.extend(decode_step(model, state) for _ in range(bank.cap - length))
    hashes.append(prefill_digest(state, output))
    return hashes


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", type=int, nargs=2, required=True)
    parser.add_argument("--prefix", type=int, required=True)
    parser.add_argument("--suffix", type=int, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--kv-layout", choices=("head_major", "token_major"), default="head_major")
    parser.add_argument("--panel-cols", type=int, choices=(128, 256, 512, 1024, 2048), default=256)
    parser.add_argument("--scratch-mib", type=float, required=True)
    parser.add_argument("--native-cap-mib", type=int,
                        help="Cap native CUDA reservations during append and Graph construction")
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--nsight", action="store_true", help="Capture one verified suffix prefill Graph")
    args = parser.parse_args()
    prefix, suffix, steps = args.prefix, args.suffix, 8
    if min(prefix, suffix, args.repeats) < 1 or abs(args.offsets[0] - args.offsets[1]) < prefix + suffix:
        parser.error("Use positive lengths and independent prefixes")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + prefix + suffix)
    config = model.config
    capacity = prefix + suffix + steps
    if capacity > config.max_position_embeddings:
        parser.error("The two turns and their decode tail must fit the model context")
    mem = int(args.scratch_mib * 2**19)
    layers, heads = config.num_hidden_layers, config.num_key_value_heads
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    panel = min(args.panel_cols, config.hidden_size)
    token_major = args.kv_layout == "token_major"
    page_heads, page_width = (1, heads * dim) if token_major else (heads, dim)
    plan, fallback, page_elements = plan_suffix(suffix, layers, page_heads, page_width, config.intermediate_size,
                                                config.num_experts_per_tok, panel, mem)
    physical_shape = (capacity, heads, dim) if token_major else (heads, capacity, dim)
    physical = torch.empty((layers, 2, 1, *physical_shape), dtype=model.dtype, device=model.device)
    bank = SuffixBank(physical, prefix, suffix, page_elements, token_major=token_major)
    backing = bank.backing
    path = SuffixExperts(model, bank, plan, fallback, args.block_m, panel, mem)
    fixtures = [snapshot_prefix(model, prompt_batch(tokens, offset, prefix, 1)) for offset in args.offsets]
    prompts = [prompt_batch(tokens, offset + prefix, suffix, 1) for offset in args.offsets]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    reference = []
    for saved, prompt in zip(fixtures, prompts, strict=True):
        restore_prefix(bank, saved)
        exact = model(prompt, past_key_values=bind_cache(backing, prefix), use_cache=True, logits_to_keep=0).logits
        all_positions = digest((exact,))
        del exact
        # Match the vocabulary projection shape of the timed, last-position Graph.
        restore_prefix(bank, saved)
        _, final = prefill(model, prompt, cache=bind_cache(backing, prefix))
        reference.append((all_positions, exact_replay(model, bank, final)))
        del final
    common = torch.cuda.memory_allocated()
    path.setup(args.policy)

    def verify(address):
        before = digest((backing[..., :prefix, :],))
        exact = model(prompts[address], past_key_values=bank.start(), use_cache=True, logits_to_keep=0).logits
        assert digest((exact,)) == reference[address][0]
        assert before == digest((backing[..., :prefix, :],))
        assert (backing[..., prefix + suffix:, :] == TAIL_SENTINEL).all().item()

    for address in (0, 1):
        restore_prefix(bank, fixtures[address])
        verify(address)
    restore_prefix(bank, fixtures[0])
    input_buffer = prompts[0].clone()

    def call():
        return prefill(model, input_buffer, cache=bank.start())[1]

    native_cap = None if args.native_cap_mib is None else args.native_cap_mib * 2**20
    def apply_cap(phase):
        print(f"append_cap_stage {phase}", flush=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if torch.cuda.memory_reserved() > native_cap:
            raise torch.OutOfMemoryError("Existing append state exceeds the configured native CUDA cap")
        torch.cuda.set_per_process_memory_fraction(native_cap / total)

    if native_cap is not None:
        if torch.cuda.get_allocator_backend() != "native":
            raise ValueError("The append cap requires the native CUDA allocator")
        _, total = torch.cuda.mem_get_info()
        if not 0 < native_cap <= total:
            raise ValueError("Choose a positive native CUDA cap within the device capacity")
        apply_cap("eager_measurement")
    _, memory = measure(call, None, False, True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if native_cap is not None:
        print("append_cap_stage graph_construction", flush=True)
    graph, output = capture(call)
    graph_peak_allocated = torch.cuda.max_memory_allocated()
    graph_peak_reserved = torch.cuda.max_memory_reserved()
    if native_cap is not None and max(graph_peak_reserved, memory["peak_reserved_bytes"]) > native_cap:
        raise RuntimeError("Native allocation exceeded the append cap")
    if native_cap is not None:
        # Accuracy checks and CPU fixture transfers have their own allocation footprint.
        torch.cuda.set_per_process_memory_fraction(1.0)
        print("append_cap_stage verification_outside_cap", flush=True)
    elapsed = ([], [])
    replay_peak_reserved = replay_peak_allocated = 0
    for address in (0, 1, 0):
        input_buffer.copy_(prompts[address])
        restore_prefix(bank, fixtures[address])
        prior = digest((backing[..., :prefix, :],))
        graph.replay()
        assert prior == digest((backing[..., :prefix, :],))
        assert (backing[..., prefix + suffix:, :] == TAIL_SENTINEL).all().item()
        active_policy = path.policy
        path.policy = None
        hashes = exact_replay(model, bank, output)
        if hashes != reference[address][1]:
            differences = [i for i, (current, expected) in enumerate(zip(hashes, reference[address][1], strict=True))
                           if current != expected]
            raise AssertionError(f"Graph round {address} differs from the reference at verification stages {differences}")
        path.policy = active_policy
        restore_prefix(bank, fixtures[address])
        if native_cap is not None:
            apply_cap("append_graph_replay")
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            elapsed[address].append(start.elapsed_time(end))
        replay_peak_reserved = max(replay_peak_reserved, torch.cuda.max_memory_reserved())
        replay_peak_allocated = max(replay_peak_allocated, torch.cuda.max_memory_allocated())
        if native_cap is not None:
            if replay_peak_reserved > native_cap:
                raise RuntimeError("Graph replay exceeded the append cap")
            torch.cuda.set_per_process_memory_fraction(1.0)
            print("append_cap_stage verification_outside_cap", flush=True)
    if args.nsight:
        address = 1
        input_buffer.copy_(prompts[address])
        restore_prefix(bank, fixtures[address])
        label = f"kv-suffix-prefill/{config.model_type}/{args.policy}/{prefix}/{suffix}/{args.offsets[address]}"
        with capture_range(True), torch.cuda.nvtx.range(label):
            graph.replay()
            torch.cuda.synchronize()
    chosen = [fallback] * layers if args.policy == "external_same_scratch" else plan
    write_csv(args.output, [{"policy": args.policy, "model": config.model_type, "offsets": "|".join(map(str, args.offsets)),
                             "prefix": prefix, "suffix": suffix, "steps": steps, "block_m": args.block_m,
                             "panel_cols": panel, "kv_layout": args.kv_layout,
                             "page_table_bytes": bank.ids.nbytes + path.external_ids.nbytes,
                             "reference_logit_and_decode_digests": "|".join(
                                 value for full, continuation in reference for value in (full, *continuation)
                             ),
                             "profiled": args.nsight, "native_cap_bytes": native_cap,
                             "kv_backing_bytes": backing.nbytes, "head_page_bytes": page_elements * backing.element_size(),
                             "head_suffix_unused_bytes": (suffix * page_width - page_elements) * backing.element_size(),
                             "external_scratch_bytes": path.external.nbytes, "reference_allocated_bytes": common,
                             "absolute_additional_peak_bytes": memory["peak_allocated_bytes"] - common,
                             "graph_cuda_ms": (median(elapsed[0]) + median(elapsed[1])) / 2,
                             "graph_cuda_a_each_ms": "|".join(map(str, elapsed[0])),
                             "graph_cuda_b_each_ms": "|".join(map(str, elapsed[1])),
                             "graph_peak_allocated_bytes": graph_peak_allocated,
                             "graph_peak_reserved_bytes": graph_peak_reserved,
                             "replay_peak_allocated_bytes": replay_peak_allocated,
                             "replay_peak_reserved_bytes": replay_peak_reserved,
                             "captured_final_suffix_and_decode_exact": 3, "eager_all_suffix_logits_exact": 2,
                             "never_lend_decode_tail_bytes": backing[..., prefix + suffix:, :].nbytes,
                             "maximum_loan_bytes": (max(chunk.pages for chunk in chosen) * bank.pages.shape[1]
                                                    * backing.element_size() if args.policy == "borrow" else 0),
                             "plan_windows": "|".join(str(chunk.tokens) for chunk in chosen),
                             "plan_paged_workspace": "|".join(str(chunk.pages) for chunk in chosen),
                             **memory}])


if __name__ == "__main__":
    main()
