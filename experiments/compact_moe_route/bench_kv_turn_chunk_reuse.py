"""Interleave an incumbent decode with a cached turn whose next KV chunk can lend scratch."""

import argparse
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from statistics import median

import torch

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, decode_step
from experiments.compact_moe_route.bench_kv_suffix_reuse import (
    SuffixBank, SuffixExperts, TAIL_SENTINEL, MappedSuffixBank, Window, plan_suffix, restore_prefix, snapshot_prefix,
)
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import digest
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.kv_commit import COMMIT_MODES, commit_prompt_kv


MAPPED = ("choose_band", "split_operands", "two_bands")
POLICIES = ("external", "chunk_local", "future_tokens", *MAPPED)


@dataclass(frozen=True)
class Chunk:
    bank: SuffixBank
    plan: list[Window]
    fallback: Window

    @property
    def end(self):
        return self.bank.prefix + self.bank.suffix


def capture_schedule(calls):
    # In-order, nonoverlapping replays let all stages reuse the same graph pool.
    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    graphs, outputs = [], []
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for call in calls:
            call()
    stream.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for call in calls:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            output = call()
        graphs.append(graph)
        outputs.append(output)
    return graphs, outputs


def time_schedule(graphs, repeats):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(graphs) + 1)]
    durations = []
    for _ in range(repeats):
        events[0].record()
        for graph, event in zip(graphs, events[1:], strict=True):
            graph.replay()
            event.record()
        events[-1].synchronize()
        durations.append(tuple(events[0].elapsed_time(event) for event in events[1:]))
    return durations


def incumbent_fixture(model, prompt):
    state, _ = prefill(model, prompt)
    storage = tuple((layer.keys.cpu(), layer.values.cpu()) for layer in state.cache.layers)
    return storage, state.token.cpu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=int, required=True)
    parser.add_argument("--chunks", type=int, nargs="+", required=True)
    parser.add_argument("--offsets", type=int, nargs=2, required=True)
    parser.add_argument("--incumbent-prefix", type=int, default=1536)
    parser.add_argument("--incumbent-order", choices=("boundary", "first"), default="boundary")
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--panel-cols", type=int, choices=(128, 256, 512, 1024, 2048), default=256)
    parser.add_argument("--scratch-mib", type=float, required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--intermediate-commit", choices=COMMIT_MODES, default="full")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    lookahead = args.policy in ("future_tokens", *MAPPED)
    if (len(args.chunks) not in (1, 2) or min(args.prefix, args.incumbent_prefix, args.repeats, *args.chunks) < 1
            or lookahead and len(args.chunks) != 2):
        parser.error("Use one or two positive chunks. Future-token loans require two chunks.")
    end = args.prefix + sum(args.chunks)
    fixture_size = end + args.incumbent_prefix
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < fixture_size:
        parser.error("Provide two disjoint append/incumbent fixture pairs")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + fixture_size)
    cfg = model.config
    tail = 4
    if max(end, args.incumbent_prefix + 1) + tail > cfg.max_position_embeddings:
        parser.error("Both requests and their decode tails must fit the model context")
    heads, layers = cfg.num_key_value_heads, cfg.num_hidden_layers
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    panel = min(args.panel_cols, cfg.hidden_size)
    elements = int(args.scratch_mib * 2**19)

    def allocate(capacity):
        return torch.empty((layers, 2, 1, heads, capacity, dim), dtype=model.dtype, device=model.device)

    storage, incumbent = allocate(end + tail), allocate(args.incumbent_prefix + 1 + tail)
    initial = SuffixBank(storage, args.prefix, end - args.prefix, 0)
    incumbent_bank = SuffixBank(incumbent, args.incumbent_prefix, 1, 0)
    chunks = []
    for start, size in zip(accumulate((args.prefix, *args.chunks)), args.chunks):
        future_tokens = end - start - size if lookahead else 0
        bands = args.policy if args.policy in MAPPED and future_tokens else None
        plan, fallback, page = plan_suffix(size, layers, heads, dim, cfg.intermediate_size,
                                           cfg.num_experts_per_tok, panel, elements,
                                           future_tokens=future_tokens, bands=bands)
        if bands:
            bank = MappedSuffixBank(storage, start, size, page, future_tokens=future_tokens, plan=plan)
        else:
            bank = SuffixBank(storage, start, size, page, future_tokens=future_tokens)
        chunks.append(Chunk(bank, plan, fallback))
    first = chunks[0]
    incumbent_index = 0 if args.incumbent_order == "first" else 1
    path = SuffixExperts(model, first.bank, first.plan, first.fallback, args.block_m, panel, elements)
    fixtures = [(snapshot_prefix(model, prompt_batch(tokens, offset, args.prefix, 1)),
                 incumbent_fixture(model, prompt_batch(tokens, offset + end, args.incumbent_prefix, 1)))
                for offset in args.offsets]
    prompts = [tuple(prompt_batch(tokens, offset + chunk.bank.prefix, chunk.bank.suffix, 1) for chunk in chunks)
               for offset in args.offsets]
    inputs = tuple(prompt.clone() for prompt in prompts[0])
    incumbent_input = fixtures[0][1][1].to(model.device)
    mode = "external_same_scratch" if args.policy == "external" else "borrow"

    def restore(address):
        saved, (saved_incumbent, token) = fixtures[address]
        restore_prefix(initial, saved)
        restore_prefix(incumbent_bank, saved_incumbent)
        incumbent[..., args.incumbent_prefix:, :].fill_(TAIL_SENTINEL)
        incumbent_input.copy_(token)
        for target, prompt in zip(inputs, prompts[address], strict=True):
            target.copy_(prompt)

    def append(chunk, prompt, use_workspace, all_positions):
        path.bank, path.plan, path.fallback = chunk.bank, chunk.plan, chunk.fallback
        path.policy = mode if use_workspace else None
        cache = chunk.bank.start() if use_workspace else bind_cache(storage, chunk.bank.prefix)
        if all_positions:
            return model(prompt, past_key_values=cache, use_cache=True, logits_to_keep=0).logits, None
        if chunk is chunks[-1]:
            state, logits = prefill(model, prompt, cache=cache)
            return logits, state.token
        commit_prompt_kv(model, prompt, cache, args.intermediate_commit if use_workspace else "full")
        return None, None

    def decode_incumbent():
        path.policy = None
        state, logits = prefill(model, incumbent_input, cache=bind_cache(incumbent, args.incumbent_prefix))
        return logits, state.token

    def schedule(use_workspace, all_positions=False):
        calls = [
            lambda chunk=chunk, prompt=prompt: append(chunk, prompt, use_workspace, all_positions)
            for chunk, prompt in zip(chunks, inputs, strict=True)
        ]
        calls.insert(incumbent_index, decode_incumbent)
        return calls

    append_lengths = [chunk.end for chunk in chunks]
    append_lengths.insert(incumbent_index, args.prefix if incumbent_index == 0 else first.end)
    visible = [(length, args.incumbent_prefix + (index >= incumbent_index))
               for index, length in enumerate(append_lengths)]
    first_index = int(incumbent_index == 0)
    final_index = len(visible) - 1 - (incumbent_index == len(visible) - 1)

    def check_unwritten_chunk(loan_pages):
        aperture = storage.view(-1, initial.cap * dim)[:, first.end * dim:end * dim]
        if not loan_pages:
            assert torch.isnan(aperture).all().item()
            return
        page_elements = first.bank.page_elements
        per_head = aperture.shape[1] // page_elements
        full, extra = divmod(min(loan_pages, aperture.shape[0] * per_head), per_head)
        assert torch.isnan(aperture[:full, per_head * page_elements:]).all().item()
        assert torch.isnan(aperture[full:full + bool(extra), extra * page_elements:]).all().item()
        assert torch.isnan(aperture[full + bool(extra):]).all().item()
        assert not torch.isnan(aperture).all().item()

    loan_pages = 0
    if lookahead and first.bank.page_elements:
        future_capacity = layers * 2 * heads * ((end - first.end) * dim // first.bank.page_elements)
        def future_pages(window):
            if window.loan_source == "later_layers":
                return 0
            if window.loan_source == "fc1_future":
                return window.fc1_pages
            if window.loan_source == "fc2_future":
                return window.fc2_pages
            return min(window.pages, future_capacity)

        plan = first.plan if args.intermediate_commit == "full" else first.plan[:-1]
        loan_pages = max(map(future_pages, plan), default=0)

    def verify(address, calls, captured=None, all_positions=False, use_workspace=False):
        restore(address)
        hashes, outputs = [], []
        for i, (call, (append_length, incumbent_length)) in enumerate(zip(calls, visible, strict=True)):
            result = call()
            output = result if captured is None else captured[i]
            if not all_positions:
                outputs.append(output)
            assert (storage[..., end:, :] == TAIL_SENTINEL).all().item()
            assert (incumbent[..., incumbent_length:, :] == TAIL_SENTINEL).all().item()
            if len(chunks) == 2 and i < final_index:
                pages_written = loan_pages if use_workspace and i >= first_index else 0
                check_unwritten_chunk(pages_written)
            values = [value for value in output if value is not None]
            hashes.append(digest((*values, storage[..., :append_length, :], incumbent[..., :incumbent_length, :])))
        if not all_positions:
            path.policy = None
            for bank, length, position in ((storage, end, final_index),
                                           (incumbent, args.incumbent_prefix + 1, incumbent_index)):
                logits, token = outputs[position]
                hashes.append(digest((logits, token)))
                state = Cohort(token, bind_cache(bank, length))
                hashes.extend(decode_step(model, state) for _ in range(tail))
                hashes.append(digest((bank,)))
        return hashes

    refs = [verify(address, schedule(False)) for address in (0, 1)]
    eager_refs = [verify(address, schedule(False, True), all_positions=True) for address in (0, 1)]
    common = torch.cuda.memory_allocated()
    path.setup(mode)
    for address in (0, 1):
        assert verify(address, schedule(True, True), all_positions=True, use_workspace=True) == eager_refs[address]

    restore(0)
    calls = schedule(True)

    def run():
        for call in calls:
            call()

    _, memory = measure(run, None, False, True)
    graphs, outputs = capture_schedule(calls)
    graph_allocated = torch.cuda.max_memory_allocated()
    graph_reserved = torch.cuda.max_memory_reserved()
    run_rows = []
    for address in (0, 1, 0):
        assert verify(address, [graph.replay for graph in graphs], outputs, use_workspace=True) == refs[address]
        restore(address)
        run_rows.append(time_schedule(graphs, args.repeats))
    fields = ["first_chunk_ready_ms", "append_ready_ms"] if len(chunks) == 2 else ["append_ready_ms"]
    fields.insert(incumbent_index, "incumbent_gpu_token_ready_ms")
    if args.nsight:
        restore(1)
        with capture_range(True):
            for label, graph in zip(fields, graphs, strict=True):
                region = f"kv-turn-chunk/{cfg.model_type}/{args.policy}/{args.offsets[1]}/{label}"
                with torch.cuda.nvtx.range(region):
                    graph.replay()
                    torch.cuda.synchronize()
    row = {
        "model": cfg.model_type, "profiled": args.nsight, "policy": args.policy, "prefix": args.prefix, "chunks": "|".join(map(str, args.chunks)),
        "intermediate_commit": args.intermediate_commit,
        "incumbent_prefix": args.incumbent_prefix, "incumbent_order": args.incumbent_order,
        "offsets": "|".join(map(str, args.offsets)),
        "block_m": args.block_m, "panel_cols": panel, "external_scratch_bytes": path.external.nbytes,
        "eager_resident_bytes": memory["resident_bytes"], "eager_peak_allocated_bytes": memory["peak_allocated_bytes"],
        "additional_eager_peak_bytes": memory["peak_allocated_bytes"] - common,
        "graph_peak_allocated_bytes": graph_allocated, "graph_peak_reserved_bytes": graph_reserved,
        "graph_replay_exact": 3, "eager_all_positions_exact": 2,
        "append_reference_logit_decode_kv_digests": "|".join(
            digest for replay in refs for digest in replay[len(calls):len(calls) + tail + 2]
        ),
    }
    for index, chunk in enumerate(chunks):
        plan = [chunk.fallback] * layers if args.policy == "external" else chunk.plan
        row[f"chunk_{index}_loan_sources"] = "|".join(window.loan_source for window in plan)
        row[f"chunk_{index}_windows"] = "|".join(str(window.tokens) for window in plan)
        row[f"chunk_{index}_fc1_calls"] = sum((chunk.bank.suffix + window.tokens - 1) // window.tokens for window in plan)
        row[f"chunk_{index}_head_page_bytes"] = chunk.bank.page_elements * storage.element_size()
        tables = chunk.bank.layer_ids if isinstance(chunk.bank, MappedSuffixBank) else [chunk.bank.ids]
        row[f"chunk_{index}_page_table_bytes"] = sum(ids.nbytes for ids in tables)
        row[f"chunk_{index}_maximum_loan_bytes"] = max(window.pages for window in plan) * row[f"chunk_{index}_head_page_bytes"]
    for index, field in enumerate(fields):
        row[field] = (median(row[index] for row in run_rows[0] + run_rows[2])
                      + median(row[index] for row in run_rows[1])) / 2
        row[field + "_each"] = "|".join(str(row[index]) for runs in run_rows for row in runs)
    row["makespan_ms"] = row[fields[-1]]
    write_csv(args.output, [row])


if __name__ == "__main__":
    main()
