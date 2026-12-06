"""Reuse a short request's expert scratch in another request after its own KV loan expires."""

import argparse
import json
from math import ceil, lcm, prod
from pathlib import Path
from random import Random
from statistics import median

import torch

from experiments.compact_moe_route.bench_decode_workspace import DecodeExperts, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, decode_step, prefill_digest
from experiments.compact_moe_route.bench_kv_suffix_reuse import SuffixBank, TAIL_SENTINEL, restore_prefix, snapshot_prefix
from experiments.compact_moe_route.bench_kv_turn_wave import capture_lane
from experiments.compact_moe_route.bench_model_peak_budget import full_route_donor, write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_paged_expert_scratch import planned_route
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder, StepInputs, pack_routed_rows
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.joint_kv_workspace import combined_page_offsets, plan_joint_workspace
from experiments.compact_moe_route.joint_route import prepare_joint_route
from experiments.compact_moe_route.joint_virtual_experts import run_virtual_experts
from experiments.compact_moe_route.workspace_output import workspace_sizes


KV_JOINT_POLICIES = ("joint_borrow", "joint_self")
PAGED_JOINT_POLICIES = (*KV_JOINT_POLICIES, "joint_paged")
VIRTUAL_COMPARISON = ("joint", "joint_virtual", "joint_virtual_residual")
ROUTE_POLICIES = ("joint_routed_residual", "joint_routed_cat_residual")
VIRTUAL_POLICIES = (*VIRTUAL_COMPARISON[1:], *ROUTE_POLICIES)
DIRECT_JOINT_POLICIES = ("joint", *VIRTUAL_POLICIES, "joint_routed_packed")
JOINT_POLICIES = (*DIRECT_JOINT_POLICIES, "joint_flat", "joint_matched", "joint_pooled", *PAGED_JOINT_POLICIES)
POLICIES = ("private", "private_ordered", "pool", "slab", "serial", *JOINT_POLICIES)


def handoff_geometry(layers, heads, dim, suffix, top_k, intermediate, panel):
    row_alignment = lcm(intermediate, panel)
    page = suffix * dim // row_alignment * row_alignment
    if not page:
        raise ValueError("The active suffix cannot hold an aligned activation and panel row")
    pages = tuple(ceil(n / page) for n in workspace_sizes(suffix, top_k, intermediate, panel))
    cut = layers - ceil(sum(pages) / (2 * heads))
    if not 0 < cut < layers:
        raise ValueError("The first request must sustain some, but not all, layers on its own suffix")
    return cut, page, pages


def replay_stages(policy, streams, launches, *, profile_prefix=None):
    front_stream, donor_stream, tail_stream = streams
    names = ("first_front", "second", "first_tail")
    events = {name: torch.cuda.Event(enable_timing=True) for name in names}
    start = torch.cuda.Event(enable_timing=True)
    tail_start = torch.cuda.Event(enable_timing=True)
    host = torch.cuda.current_stream()
    start.record()

    def submit(name, stream, waits):
        with torch.cuda.stream(stream):
            for dependency in waits:
                stream.wait_event(dependency)
            if name == "first_tail":
                tail_start.record()
            if profile_prefix is None:
                launches[name].graph.replay()
            else:
                with torch.cuda.nvtx.range(f"{profile_prefix}/{name}"):
                    launches[name].graph.replay()
            events[name].record()

    if policy == "serial":
        submit("second", donor_stream, (start,))
        submit("first_front", front_stream, (events["second"],))
    else:
        submit("first_front", front_stream, (start,))
        submit("second", donor_stream, (start,))
    tail_dependencies = (events["first_front"],)
    if policy != "private":
        tail_dependencies += (events["second"],)
    submit("first_tail", tail_stream, tail_dependencies)
    host.wait_event(events["first_tail"])
    host.wait_event(events["second"])
    host.synchronize()
    front, donor, tail = (start.elapsed_time(events[name]) for name in names)
    return front, donor, tail, start.elapsed_time(tail_start)


def paired_joint_timings(count, seed, model_type, panel_cols, offsets, restore, execute, verify_outputs, references,
                         policies=VIRTUAL_COMPARISON):
    """Alternate captures on one GPU; per-process memory comparisons belong to individual runs."""
    stream = torch.cuda.Stream()
    launches = {}
    for policy in policies:
        restore(0)
        graph, = capture_lane(stream, (lambda policy=policy: execute(policy),))
        launches[policy] = graph

    def replay(stage):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            start.record()
            stage.graph.replay()
            end.record()
        end.synchronize()
        return start.elapsed_time(end)

    for address in (0, 1, 0):
        for graph in launches.values():
            restore(address)
            replay(graph)
            outputs = (graph.outputs[:2], graph.outputs[2:])
            assert verify_outputs(outputs) == references[address]

    rng = Random(seed)
    result = []
    for block in range(count):
        for address in (block % 2, 1 - block % 2):
            order = list(policies)
            rng.shuffle(order)
            for position, policy in enumerate(order):
                restore(address)
                measured = replay(launches[policy])
                result.append({
                    "model": model_type, "panel_cols": panel_cols, "policy": policy, "block": block,
                    "order_in_block": position, "address": address, "offset": offsets[address],
                    "paired_seed": seed, "both_ready_ms": measured, "exact_replays_per_policy": 3,
                })
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", type=int, nargs=2, required=True)
    parser.add_argument("--prefixes", type=int, nargs=2, default=(2560, 2048))
    parser.add_argument("--suffixes", type=int, nargs=2, default=(512, 256))
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--panel-cols", type=int, choices=(128, 256, 512, 1024, 2048), default=256)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--joint-scratch-mib", type=float, default=8)
    parser.add_argument("--joint-window-priority", choices=("rows", "launches"), default="rows")
    parser.add_argument("--native-cap-mib", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--paired-joint-replays", type=int)
    parser.add_argument("--paired-seed", type=int, default=412)
    parser.add_argument("--paired-route", action="store_true")
    parser.add_argument("--paired-packed-route", action="store_true")
    parser.add_argument("--paired-combine", action="store_true")
    parser.add_argument("--joint-route-block", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--joint-combine-block", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--joint-combine-order", choices=("token", "column"), default="token")
    args = parser.parse_args()
    comparisons = (args.paired_route, args.paired_combine, args.paired_packed_route)
    if any(comparisons) and args.paired_joint_replays is None:
        parser.error("Specify the number of interleaved replays for the comparison")
    if sum(comparisons) > 1:
        parser.error("Choose one paired comparison")
    if args.paired_joint_replays is not None and (
        args.paired_joint_replays < 1 or args.policy != "joint" or args.native_cap_mib is not None or args.nsight
    ):
        parser.error("Paired timing expects joint policy, positive blocks, and separately captured memory measurements")
    lengths = tuple(p + n for p, n in zip(args.prefixes, args.suffixes, strict=True))
    span = sum(lengths)
    if (min(*args.prefixes, *args.suffixes, args.repeats) < 1 or min(args.offsets) < 0
            or abs(args.offsets[0] - args.offsets[1]) < span):
        parser.error("Use disjoint fixtures with positive lengths")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + span)
    cfg = model.config
    if max(lengths) + 4 > cfg.max_position_embeddings or cfg.hidden_size % args.panel_cols:
        parser.error("The context and panel must fit the model")
    layers, heads, hidden = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size
    dim = getattr(cfg, "head_dim", None) or hidden // cfg.num_attention_heads
    top_k, intermediate = cfg.num_experts_per_tok, cfg.intermediate_size
    joint = args.policy in JOINT_POLICIES
    combine_options = {"combine_block": args.joint_combine_block, "column_major": args.joint_combine_order == "column"}
    joint_flat = joint and args.policy not in DIRECT_JOINT_POLICIES
    if joint:
        cut, page, fc1_pages, fc2_pages = None, 0, None, None
    else:
        cut, page, (fc1_pages, fc2_pages) = handoff_geometry(
            layers, heads, dim, args.suffixes[0], top_k, intermediate, args.panel_cols,
        )
    path = DecodeExperts(model)
    path.choice = (args.block_m, "mixed", False)
    decoder = LayerwiseDecoder(model, args.block_m)
    shapes = tuple((layers, 2, 1, heads, length + 4, dim) for length in lengths)
    space = None
    layer_pages = ()
    second_bank_layers = 0
    joint_plan = None
    if joint_flat:
        joint_plan = plan_joint_workspace(layers, heads, dim, hidden, intermediate, top_k, args.suffixes,
                                          args.panel_cols, int(args.joint_scratch_mib * 2**19),
                                          include_peer=args.policy != "joint_self",
                                          window_priority=args.joint_window_priority)
        space = torch.empty(sum(map(prod, shapes)), device=model.device, dtype=model.dtype)
        buffers = tuple(branch.view(shape) for branch, shape in zip(space.split(tuple(map(prod, shapes))), shapes, strict=True))
        offset_type = torch.int32 if space.numel() <= torch.iinfo(torch.int32).max else torch.int64
        if args.policy in PAGED_JOINT_POLICIES:
            per_layer_offsets = []
            for layer, window in enumerate(joint_plan.windows):
                if args.policy == "joint_paged":
                    offsets = range(0, window.pages * joint_plan.page_elements, joint_plan.page_elements or 1)
                else:
                    offsets = combined_page_offsets(shapes, args.prefixes, args.suffixes, joint_plan.page_elements,
                                                    layer, window.pages)
                    second_bank_layers += bool(offsets) and offsets[-1] >= prod(shapes[0])
                per_layer_offsets.append(torch.tensor(offsets, device=model.device, dtype=offset_type))
            layer_pages = tuple(per_layer_offsets)
    else:
        buffers = tuple(torch.empty(shape, device=model.device, dtype=model.dtype) for shape in shapes)
    banks = [SuffixBank(buffer, prefix, suffix, page if idx == 0 else 0)
             for idx, (buffer, prefix, suffix) in enumerate(zip(buffers, args.prefixes, args.suffixes, strict=True))]
    fixtures, prompts = [], []
    for offset in args.offsets:
        starts = (offset, offset + lengths[0])
        fixtures.append([snapshot_prefix(model, prompt_batch(tokens, start, prefix, 1))
                         for start, prefix in zip(starts, args.prefixes, strict=True)])
        prompts.append([prompt_batch(tokens, start + prefix, suffix, 1)
                        for start, prefix, suffix in zip(starts, args.prefixes, args.suffixes, strict=True)])
    inputs = [t.clone() for t in prompts[0]]
    bridge = None if joint else torch.empty((1, args.suffixes[0], hidden), dtype=model.dtype, device=model.device)
    element_bytes = banks[0].backing.element_size()
    position_context = None
    scratch = None

    def restore(address):
        for bank, saved in zip(banks, fixtures[address], strict=True):
            restore_prefix(bank, saved)
        for inp, saved in zip(inputs, prompts[address], strict=True):
            inp.copy_(saved)

    def cohort_for(owner, cache=None):
        bank = banks[owner]
        return Cohort(inputs[owner], bind_cache(bank.backing, bank.prefix) if cache is None else cache)

    def run_front():
        nonlocal position_context
        bank = banks[0]
        state = decoder.inputs(cohort_for(0, bank.start()))
        for layer_index, (layer, block, weights) in enumerate(decoder.layers[:cut]):
            residual, (activation, ids, probs) = decoder.route(layer, block, state)
            selected = bank.future(layer_index, fc1_pages + fc2_pages)
            result = planned_route(activation, ids, probs, weights, activation, bank.pages, bank.pages,
                                   args.panel_cols, args.block_m, page_elements=page,
                                   activation_pages=selected[:fc1_pages], panel_pages=selected[fc1_pages:],
                                   page_stride=bank.page_stride)
            decoder.finish_layer(layer, state, residual, result)
            del residual, activation, ids, probs, result
        bridge.copy_(state.hidden)
        position_context = (state.position, state.mask, state.rotary)
        return ()

    def run_dense(cohort, state, layer_indices, width):
        for layer, block, weights in layer_indices:
            residual, routed = decoder.route(layer, block, state)
            output = full_route_donor(*routed, weights, width, args.block_m, scratch=scratch)
            decoder.finish_layer(layer, state, residual, output)
            del residual, routed, output
        logits = decoder.output(state, cohort, last_only=True)
        return logits, cohort.token

    def run_second():
        cohort = cohort_for(1)
        return run_dense(cohort, decoder.inputs(cohort), decoder.layers, hidden)

    def run_tail():
        cohort = cohort_for(0)
        state = StepInputs(bridge, *position_context, cohort.cache)
        return run_dense(cohort, state, decoder.layers[cut:], args.panel_cols)

    def run_joint(policy=None, combine_override=None):
        policy = args.policy if policy is None else policy
        options = combine_options if combine_override is None else combine_override
        first, second = (cohort_for(idx) for idx in (0, 1))
        a, b = decoder.inputs(first), decoder.inputs(second)
        for index, (layer, block, weights) in enumerate(decoder.layers):
            first_residual, first_routed = decoder.route(layer, block, a)
            second_residual, second_routed = decoder.route(layer, block, b)
            if policy in ("joint_virtual_residual", *ROUTE_POLICIES):
                scale = layer.residual_multiplier if decoder.granite else 1.0
                route_block = args.joint_route_block if policy in ROUTE_POLICIES else None
                run_virtual_experts(first_routed, second_routed, weights, args.panel_cols, args.block_m,
                                    residuals=(first_residual, second_residual), scale=scale, route_block=route_block,
                                    route_cat=policy == "joint_routed_cat_residual", **options)
                a.hidden, b.hidden = first_residual, second_residual
                del first_residual, second_residual, first_routed, second_routed
                continue
            if policy == "joint_virtual":
                first_output, second_output = run_virtual_experts(first_routed, second_routed, weights,
                                                                  args.panel_cols, args.block_m, **options)
            else:
                first_output, second_output = run_packed_joint(index, first_routed, second_routed, weights, policy)
            decoder.finish_layer(layer, a, first_residual, first_output)
            decoder.finish_layer(layer, b, second_residual, second_output)
            del first_residual, second_residual, first_routed, second_routed, first_output, second_output
        first_logits = decoder.output(a, first, last_only=True)
        second_logits = decoder.output(b, second, last_only=True)
        return first_logits, first.token, second_logits, second.token

    def run_packed_joint(index, first_routed, second_routed, weights, policy):
        packed = pack_routed_rows(first_routed, second_routed)
        if joint_plan is None:
            route = None
            if policy == "joint_routed_packed":
                route = prepare_joint_route(first_routed[1], second_routed[1], weights[0].shape[0],
                                            block=args.joint_route_block)
            full_route_donor(*packed, weights, args.panel_cols, args.block_m, route=route)
        else:
            window = joint_plan.windows[-1 if args.policy == "joint_flat" else index]
            for start in range(0, sum(args.suffixes), window.rows):
                rows = tuple(part[start:start + window.rows] for part in packed)
                if args.policy in PAGED_JOINT_POLICIES and window.pages:
                    pages = layer_pages[index]
                    workspace = scratch if args.policy == "joint_paged" else space
                    planned_route(*rows, weights, rows[0], workspace, workspace, window.cols, args.block_m,
                                  page_elements=joint_plan.page_elements, activation_pages=pages[:window.activation_pages],
                                  panel_pages=pages[window.activation_pages:], page_stride=1)
                else:
                    full_route_donor(*rows, weights, window.cols, args.block_m, scratch=scratch)
                del rows
        return packed[0].split(args.suffixes)

    def verify_outputs(outputs):
        result = []
        for bank, length, (logits, token) in zip(banks, lengths, outputs, strict=True):
            assert (bank.backing[..., length:, :] == TAIL_SENTINEL).all().item()
            state = Cohort(token, bind_cache(bank.backing, length))
            result.append(prefill_digest(state, logits))
            result.extend(decode_step(model, state) for _ in range(4))
            result.append(prefill_digest(state, logits))
        return result

    references = []
    for address in (0, 1):
        restore(address)
        eager = [prefill(model, inputs[idx], cache=cohort_for(idx).cache) for idx in (0, 1)]
        references.append(verify_outputs([(logits, state.token) for state, logits in eager]))
        del eager
    restore(0)
    if args.paired_joint_replays is not None:
        policies = (*VIRTUAL_COMPARISON, "joint_routed_residual") if args.paired_route else VIRTUAL_COMPARISON
        if args.paired_packed_route:
            policies = ("joint", "joint_routed_packed", "joint_virtual_residual", "joint_routed_residual")
        execute = run_joint
        if args.paired_combine:
            policies = ("joint", "virtual_default", "virtual_tuned")

            def execute(policy):
                if policy == "joint":
                    return run_joint("joint")
                options = {"combine_block": 256, "column_major": False} if policy == "virtual_default" else combine_options
                return run_joint("joint_virtual_residual", options)

        rows = paired_joint_timings(args.paired_joint_replays, args.paired_seed, cfg.model_type, args.panel_cols,
                                    args.offsets, restore, execute, verify_outputs, references, policies)
        if args.paired_combine:
            for row in rows:
                policy = row["policy"]
                row["combine_block"] = args.joint_combine_block if policy == "virtual_tuned" else 256
                row["combine_order"] = args.joint_combine_order if policy == "virtual_tuned" else "token"
        if args.paired_packed_route:
            for row in rows:
                row.update(prefixes="|".join(map(str, args.prefixes)), suffixes="|".join(map(str, args.suffixes)),
                           block_m=args.block_m, joint_route_block=args.joint_route_block)
        write_csv(args.output, rows)
        return
    second_elements = sum(workspace_sizes(args.suffixes[1], top_k, intermediate, hidden))
    tail_elements = sum(workspace_sizes(args.suffixes[0], top_k, intermediate, args.panel_cols))
    front_stream = torch.cuda.Stream()
    donor_stream = front_stream if args.policy == "serial" else torch.cuda.Stream()
    tail_stream = front_stream if args.policy in ("private", "private_ordered") else donor_stream
    streams = (front_stream, donor_stream, tail_stream)
    cap = None if args.native_cap_mib is None else args.native_cap_mib * 2**20
    total = torch.cuda.mem_get_info()[1]
    if cap is not None and (not 0 < cap <= total or torch.cuda.get_allocator_backend() != "native"):
        parser.error("Specify a valid native allocator cap")

    def apply_cap(stage):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if cap is not None:
            print(f"handoff_cap_begin {stage}", flush=True)
            if torch.cuda.memory_reserved() > cap:
                raise torch.OutOfMemoryError("The resident handoff exceeds the requested cap")
            torch.cuda.set_per_process_memory_fraction(cap / total)

    def remove_cap():
        if cap is not None:
            assert torch.cuda.max_memory_reserved() <= cap
            torch.cuda.set_per_process_memory_fraction(1.0)
            print("handoff_cap_end", flush=True)

    apply_cap("graph_construction")
    torch.cuda.reset_peak_memory_stats()
    if args.policy == "slab":
        scratch = banks[0].backing.new_empty(max(second_elements, tail_elements))
    elif joint_plan is not None and args.policy != "joint_pooled":
        needed = joint_plan.workspace_elements
        if args.policy == "joint_matched":
            needed = max(sum(workspace_sizes(w.rows, top_k, intermediate, w.cols)) for w in joint_plan.windows)
        elif args.policy == "joint_paged":
            needed = max(needed, max(w.pages for w in joint_plan.windows) * joint_plan.page_elements)
        scratch = banks[0].backing.new_empty(needed)
    if joint:
        joint_graph, = capture_lane(front_stream, (run_joint,))
    elif args.policy == "serial":
        donor_graph, front_graph, tail_graph = capture_lane(front_stream, (run_second, run_front, run_tail))
    elif args.policy in ("private", "private_ordered"):
        front_graph, tail_graph = capture_lane(front_stream, (run_front, run_tail))
        donor_graph, = capture_lane(donor_stream, (run_second,))
    else:
        front_graph, = capture_lane(front_stream, (run_front,))
        # Materialize the captured hidden and position tensors before the tail's eager warmup.
        with torch.cuda.stream(front_stream):
            front_graph.graph.replay()
        donor_stream.wait_stream(front_stream)
        donor_graph, tail_graph = capture_lane(donor_stream, (run_second, run_tail))
    graph_peak = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    remove_cap()
    if joint:
        outputs = (joint_graph.outputs[:2], joint_graph.outputs[2:])

        def replay(profile_prefix=None):
            begin, ready = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            with torch.cuda.stream(front_stream):
                front_stream.wait_event(begin)
                if profile_prefix is None:
                    joint_graph.graph.replay()
                else:
                    with torch.cuda.nvtx.range(f"{profile_prefix}/joint"):
                        joint_graph.graph.replay()
                ready.record()
            ready.synchronize()
            elapsed = begin.elapsed_time(ready)
            return None, elapsed, elapsed, None
    else:
        launches = {"first_front": front_graph, "second": donor_graph, "first_tail": tail_graph}
        outputs = (tail_graph.outputs, donor_graph.outputs)

        def replay(profile_prefix=None):
            return replay_stages(args.policy, streams, launches, profile_prefix=profile_prefix)

    timings = ([], [])
    replay_allocated = replay_reserved = 0
    for address in (0, 1, 0):
        restore(address)
        replay()
        assert verify_outputs(outputs) == references[address]
        restore(address)
        apply_cap("timed_replay")
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            timings[address].append(replay())
        replay_allocated = max(replay_allocated, torch.cuda.max_memory_allocated())
        replay_reserved = max(replay_reserved, torch.cuda.max_memory_reserved())
        remove_cap()
        assert verify_outputs(outputs) == references[address]
    if args.nsight:
        restore(1)
        apply_cap("profile_replay")
        torch.cuda.reset_peak_memory_stats()
        prefix = f"kv-scratch-handoff/{cfg.model_type}/{args.policy}/{cut or '-'}/{args.offsets[1]}"
        with capture_range(True):
            replay(profile_prefix=prefix)
        remove_cap()
        assert verify_outputs(outputs) == references[1]

    def balanced(values):
        return sum(median(series) for series in values) / len(values)

    write_csv(args.output, [{
        "model": cfg.model_type, "policy": args.policy, "cut": None if joint else cut, "panel_cols": args.panel_cols,
        "block_m": args.block_m, "prefixes": "|".join(map(str, args.prefixes)),
        "joint_combine_block": args.joint_combine_block if args.policy in VIRTUAL_POLICIES else None,
        "joint_combine_order": args.joint_combine_order if args.policy in VIRTUAL_POLICIES else None,
        "joint_route_block": args.joint_route_block if args.policy in (*ROUTE_POLICIES, "joint_routed_packed") else None,
        "suffixes": "|".join(map(str, args.suffixes)), "offsets": "|".join(map(str, args.offsets)),
        "native_cap_bytes": cap, "front_fc1_pages": None if joint else fc1_pages,
        "front_fc2_pages": None if joint else fc2_pages,
        "late_workspace_bytes": None if joint else tail_elements * element_bytes,
        "donor_workspace_bytes": None if joint else second_elements * element_bytes,
        "joint_expert_workspace_bytes": (
            sum(workspace_sizes(sum(args.suffixes), top_k, intermediate, args.panel_cols)) * element_bytes
            if args.policy in DIRECT_JOINT_POLICIES else None
        ),
        "joint_scratch_budget_bytes": int(args.joint_scratch_mib * 2**20) if joint_flat else None,
        "joint_window_priority": args.joint_window_priority if joint_flat else None,
        "joint_windows": (
            "|".join(f"{w.rows}x{w.cols}" for w in (
                [joint_plan.windows[-1]] * layers if args.policy == "joint_flat" else joint_plan.windows
            )) if joint_flat else None
        ),
        "joint_borrowed_layers": sum(bool(w.pages) for w in joint_plan.windows) if args.policy in KV_JOINT_POLICIES else 0,
        "joint_second_bank_layers": second_bank_layers,
        "joint_metadata_bytes": sum(ids.nbytes for ids in layer_pages),
        "explicit_slab_bytes": 0 if scratch is None else scratch.nbytes,
        "graph_peak_allocated_bytes": graph_peak[0], "graph_peak_reserved_bytes": graph_peak[1],
        "replay_peak_allocated_bytes": replay_allocated, "replay_peak_reserved_bytes": replay_reserved,
        "same_shape_exact": 3, "timed_reference_exact": 3, "profiled": args.nsight,
        "profile_exact": 1 if args.nsight else 0, "raw_gpu_ms": json.dumps(timings),
        "front_ready_ms": None if joint else balanced([[r[0] for r in rs] for rs in timings]),
        "second_ready_ms": balanced([[r[1] for r in rs] for rs in timings]),
        "first_ready_ms": balanced([[r[2] for r in rs] for rs in timings]),
        "both_ready_ms": balanced([[max(r[1], r[2]) for r in rs] for rs in timings]),
        "front_waiting_for_donor_ms": None if joint else balanced([[r[3] - r[0] for r in rs] for rs in timings]),
        "donor_finish_relative_to_front_ms": None if joint else balanced([[r[1] - r[0] for r in rs] for rs in timings]),
    }])


if __name__ == "__main__":
    main()
