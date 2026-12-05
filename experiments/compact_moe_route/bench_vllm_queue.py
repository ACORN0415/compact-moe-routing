"""Drain a fixed, untokenized-output workload with the vLLM offline engine."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from os import environ
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep

import pynvml as nvml
import torch


def mark(phase, path):
    if path:
        with Path(path).open("a") as file:
            file.write(f"{perf_counter_ns()} {phase}\n")


def staged_burst(engine, requests, outputs, phase_log, phase, schedule_samples=None):
    incumbent, *arrivals = requests
    mark(f"{phase}_incumbent_start", phase_log)
    engine.add_request(*incumbent)
    initial = ()
    while engine.has_unfinished_requests() and not initial:
        for result in engine.step():
            if result.request_id != incumbent[0]:
                raise RuntimeError("Received a request before its arrival")
            initial = tuple(result.outputs[0].token_ids)
    if len(initial) != 1 or not engine.has_unfinished_requests():
        raise RuntimeError("The incumbent must have exactly one token before the other arrivals")
    mark(f"{phase}_incumbent_end", phase_log)
    names = [entry[0] for entry in requests]
    timelines = [[] for _ in requests]
    sequences = [initial, *(() for _ in arrivals)]
    schedule_start = len(schedule_samples) if schedule_samples is not None else 0
    mark(f"{phase}_start", phase_log)
    start = perf_counter()
    for request in arrivals:
        engine.add_request(*request)
    while engine.has_unfinished_requests():
        ready = engine.step()
        when = (perf_counter() - start) * 1000
        for result in ready:
            index = names.index(result.request_id)
            sequence = tuple(result.outputs[0].token_ids)
            previous = sequences[index]
            if sequence[:len(previous)] != previous:
                raise RuntimeError("The vLLM output must accumulate from the first token")
            timelines[index].extend([when] * (len(sequence) - len(previous)))
            sequences[index] = sequence
    wall_ms = (perf_counter() - start) * 1000
    mark(f"{phase}_end", phase_log)
    if [len(ids) for ids in sequences] != outputs:
        raise RuntimeError("The actual and requested generation lengths differ")
    old_times, *new_times = timelines
    item = {
        "wall_ms": wall_ms,
        "first_ready_each_ms": [times[0] for times in timelines],
        "completion_each_ms": [times[-1] for times in timelines],
        "generated_token_ids": sequences,
        "incumbent_timeline_ms": old_times,
        "incumbent_worst_wait_ms": max(old_times[0], *(b - a for a, b in zip(old_times, old_times[1:]))),
        "both_arrivals_ready_ms": max(times[0] for times in new_times),
    }
    if schedule_samples is not None:
        execution = schedule_samples[schedule_start:]
        if not execution:
            raise RuntimeError("The staged scheduler hook did not execute in this process")
        item.update({"scheduled_tokens": sum(count for count, _, _ in execution),
                     "preemptions": sum(returns for _, returns, _ in execution),
                     "peak_scheduled_requests": max(count for _, _, count in execution)})
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("workload", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget-mib", type=int, required=True)
    parser.add_argument("--max-seqs", type=int, default=8)
    parser.add_argument("--max-batched-tokens", type=int, default=512)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--bounded-graphs", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--staged-incumbent", action="store_true",
                        help="Add two newcomers after the first output of the resident request")
    parser.add_argument("--replay-arrivals", action="store_true", help="Submit requests at the workload's relative times")
    parser.add_argument("--gpu-blocks", type=int)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.staged_incumbent and args.replay_arrivals:
        parser.error("Staged bursts and timestamped arrivals use separate workload entry points")
    if args.staged_incumbent or args.replay_arrivals:
        environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import vllm
    from vllm import LLM, SamplingParams

    phase_log = environ.get("MOE_PHASE_LOG")
    payload = args.workload.read_bytes()
    workload = json.loads(payload)
    tokens = workload["prompts"]
    outputs = workload["outputs"]
    assert len(tokens) == len(outputs) and min(outputs) > 0
    arrivals = workload.get("arrival_ms") if args.replay_arrivals else None
    if args.replay_arrivals and (arrivals is None or len(arrivals) != len(tokens)
                                 or any(not isfinite(t) or t < 0 for t in arrivals)
                                 or sorted(arrivals) != arrivals):
        parser.error("Timestamped replay requires an ordered nonnegative release time per request")
    if args.staged_incumbent and (len(outputs) != 3 or outputs[0] < 2 or outputs[1:] != [1, 1]):
        parser.error("The staggered burst uses one longer generation and two single-token arrivals")
    reference = json.loads(args.oracle.read_text())
    lengths = reference.get("prompt_lengths")
    if lengths is None:
        lengths = [reference["tokens"]] * len(reference["prompts"])
    assert reference["offset"] == workload["offset"] and lengths == list(map(len, tokens))
    if not args.staged_incumbent and "output_lengths" in reference:
        assert reference["output_lengths"] == outputs
    prompt_hashes = []
    for prompt in tokens:
        tensor = torch.tensor([prompt], dtype=torch.int64)
        digest = sha256()
        digest.update(str((tensor.shape, tensor.dtype)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
        prompt_hashes.append(digest.hexdigest())
    assert reference["prompts"] == prompt_hashes
    nvml.nvmlInit()
    gpu = nvml.nvmlDeviceGetHandleByUUID(args.gpu_uuid)
    info = nvml.nvmlDeviceGetMemoryInfo(gpu)
    driver = nvml.nvmlSystemGetDriverVersion()
    nvml.nvmlShutdown()
    cap = args.budget_mib * 2**20
    assert 0 < cap < info.total and max(0, cap - info.used) + 512 * 2**20 < info.free
    max_model_len = max(len(p) + n for p, n in zip(tokens, outputs, strict=True))
    schedule_samples = []
    if args.diagnostic:
        from vllm.v1.core.sched.scheduler import Scheduler

        schedule = Scheduler.schedule

        def tracked(scheduler):
            result = schedule(scheduler)
            schedule_samples.append((
                sum(result.num_scheduled_tokens.values()),
                sum(request.resumed_from_preemption for request in result.scheduled_cached_reqs),
                len(scheduler.running),
            ))
            return result

        Scheduler.schedule = tracked
    start = perf_counter()
    mark("construction_start", phase_log)
    compilation = {"cudagraph_capture_sizes": [1, 2, 4, 8]} if args.bounded_graphs else None
    llm = LLM(
        model=str(args.model),
        dtype="half",
        enforce_eager=args.eager,
        max_model_len=max_model_len,
        max_num_seqs=args.max_seqs,
        max_num_batched_tokens=args.max_batched_tokens,
        gpu_memory_utilization=cap / info.total,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        num_gpu_blocks_override=args.gpu_blocks,
        disable_log_stats=True,
        compilation_config=compilation,
    )
    init_ms = (perf_counter() - start) * 1000
    mark("construction_end", phase_log)
    engine = llm.llm_engine
    schedulers = getattr(engine, "scheduler", ())
    samples = []
    for repeat in range(args.repeats + 1):
        prompt_inputs = [{"prompt_token_ids": ids} for ids in tokens]
        sampling = [SamplingParams(temperature=0.0, ignore_eos=True, detokenize=False,
                                   max_tokens=max_tokens) for max_tokens in outputs]
        request_names = [f"{repeat}-{i}" for i in range(len(tokens))]
        request_ids = {name: index for index, name in enumerate(request_names)}
        first = [None] * len(tokens)
        finished = [None] * len(tokens)
        sequences = [None] * len(tokens)
        preemptions_before = sum(scheduler.num_cumulative_preemption for scheduler in schedulers)
        schedule_start = len(schedule_samples)
        phase = f"{'timed' if repeat else 'warmup'}_{repeat}"
        if args.staged_incumbent:
            requests = tuple(zip(request_names, prompt_inputs, sampling, strict=True))
            item = staged_burst(engine, requests, outputs, phase_log, phase,
                                schedule_samples if args.diagnostic else None)
            if repeat:
                samples.append(item)
            continue
        mark(f"{phase}_start", phase_log)
        requests = tuple(zip(request_names, prompt_inputs, sampling, strict=True))
        next_request = 0
        idle_time = 0.0
        start = perf_counter()
        release_times = None if arrivals is None else [start + timestamp / 1000 for timestamp in arrivals]
        while next_request < len(requests) or engine.has_unfinished_requests():
            while next_request < len(requests) and (
                release_times is None or perf_counter() >= release_times[next_request]
            ):
                engine.add_request(*requests[next_request])
                next_request += 1
            if not engine.has_unfinished_requests():
                if next_request < len(requests):
                    wait_start = perf_counter()
                    sleep(max(0.0, release_times[next_request] - wait_start))
                    idle_time += perf_counter() - wait_start
                continue
            ready = engine.step()
            when = (perf_counter() - start) * 1000
            for result in ready:
                index = request_ids[result.request_id]
                sequence = result.outputs[0].token_ids
                delay = when if arrivals is None else when - arrivals[index]
                if sequence and first[index] is None:
                    first[index] = delay
                if result.finished:
                    sequences[index] = list(sequence)
                    finished[index] = delay
        elapsed = perf_counter() - start
        mark(f"{phase}_end", phase_log)
        assert [len(ids) for ids in sequences] == outputs
        if repeat:
            item = {
                "wall_ms": elapsed * 1000, "completed_requests_per_s": len(tokens) / elapsed,
                "output_tokens_per_s": sum(outputs) / elapsed, "first_ready_each_ms": first,
                "completion_each_ms": finished, "generated_token_ids": sequences,
                "preemptions": (sum(scheduler.num_cumulative_preemption for scheduler in schedulers)
                                - preemptions_before if schedulers else None),
            }
            if arrivals is not None:
                item["idle_wait_ms"] = idle_time * 1000
            if args.diagnostic:
                execution = schedule_samples[schedule_start:]
                assert execution, "Diagnostic scheduler hook did not execute in this process"
                item.update({"scheduled_tokens": sum(count for count, _, _ in execution),
                             "preemptions": sum(returns for _, returns, _ in execution),
                             "peak_scheduled_requests": max(count for _, _, count in execution)})
            samples.append(item)
    args.output.write_text(json.dumps({
        "vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "driver": driver.decode() if isinstance(driver, bytes) else driver,
        "gpu_uuid": args.gpu_uuid, "engine": type(engine).__module__,
        "model_type": engine.model_config.hf_config.model_type, "workload_sha256": sha256(payload).hexdigest(),
        "oracle_sha256": sha256(args.oracle.read_bytes()).hexdigest(),
        "kv_block_size": engine.cache_config.block_size, "kv_gpu_blocks": engine.cache_config.num_gpu_blocks,
        "enforce_eager": args.eager, "budget_mib": args.budget_mib, "max_seqs": args.max_seqs,
        "background_device_used_mib": info.used / 2**20, "bounded_graphs": args.bounded_graphs,
        "scheduler_diagnostic": args.diagnostic,
        "staged_incumbent": args.staged_incumbent,
        "replay_arrivals": arrivals is not None,
        "max_batched_tokens": args.max_batched_tokens, "max_model_len": max_model_len,
        "gpu_blocks_override": args.gpu_blocks, "startup_ms": init_ms, "offset": workload["offset"],
        "input_tokens": sum(map(len, tokens)), "output_tokens": sum(outputs), "runs": samples,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
