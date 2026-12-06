"""Hold an independent real decode lane resident during terminal FC2 prefill."""

from statistics import median

import torch

from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, prefill_digest
from experiments.compact_moe_route.bench_prefix_hidden_kv import capture
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance, prefill


class LiveDecode:
    def __init__(self, model, prompts, steps):
        self.model = model
        self.length = prompts[0].shape[-1]
        self.steps = steps
        config = model.config
        width = model.model.layers[0].self_attn.head_dim
        shape = (config.num_hidden_layers, 2, 1, config.num_key_value_heads, self.length + steps + 4, width)
        self.backing = torch.empty(shape, device=model.device, dtype=model.dtype)
        self.token = torch.empty((1, 1), device=model.device, dtype=torch.int64)
        self.tokens = torch.empty((steps, 1, 1), device=model.device, dtype=torch.int64)
        self.logits = torch.empty((steps, 1, 1, config.vocab_size), device=model.device, dtype=model.dtype)
        self.prefixes, self.seeds, self.reference = [], [], []
        self.stream = torch.cuda.Stream()
        self.arrivals = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
        self.start = torch.cuda.Event(enable_timing=True)
        self.prefill_finished = torch.cuda.Event(enable_timing=True)
        self.prefill_stream = torch.cuda.Stream()
        for prompt in prompts:
            state, _ = prefill(model, prompt, cache=bind_cache(self.backing, 0))
            self.prefixes.append(self.backing[..., :self.length, :].cpu())
            self.seeds.append(state.token.clone())
            self.restore(len(self.seeds) - 1)
            for index in range(steps):
                self.advance(index)
            self.reference.append(self.digest())
        self.restore(0)
        pool = torch.cuda.graph_pool_handle()
        self.graphs = [capture(lambda i=i: self.advance(i), self.stream, pool=pool) for i in range(steps)]

    def advance(self, index):
        state = Cohort(self.token, bind_cache(self.backing, self.length + index))
        logits = advance(self.model, state)
        self.tokens[index].copy_(state.token)
        self.logits[index].copy_(logits)
        self.token.copy_(state.token)

    def restore(self, address):
        self.backing.fill_(-37)
        self.backing[..., :self.length, :].copy_(self.prefixes[address])
        self.token.copy_(self.seeds[address])

    def digest(self):
        return tuple(prefill_digest(Cohort(self.tokens[i], bind_cache(self.backing, self.length + i + 1)), self.logits[i])
                     for i in range(self.steps))

    def verify(self, address):
        assert self.digest() == self.reference[address]
        assert bool((self.backing[..., self.length + self.steps:, :] == -37).all())
        for expected_layer, actual_layer in zip(self.prefixes[address], self.backing, strict=True):
            assert torch.equal(expected_layer, actual_layer[..., :self.length, :].cpu())

    def one_wave(self, prefill_graph, address):
        self.token.copy_(self.seeds[address])
        self.start.record()
        with torch.cuda.stream(self.prefill_stream):
            self.prefill_stream.wait_event(self.start)
            prefill_graph.replay()
            self.prefill_finished.record()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.start)
            for graph, event in zip(self.graphs, self.arrivals, strict=True):
                graph.replay()
                event.record()
        self.prefill_finished.synchronize()
        self.arrivals[-1].synchronize()
        prefill = self.start.elapsed_time(self.prefill_finished)
        first = self.start.elapsed_time(self.arrivals[0])
        decode = self.start.elapsed_time(self.arrivals[-1])
        gaps = [first] + [a.elapsed_time(b) for a, b in zip(self.arrivals, self.arrivals[1:])]
        return dict(prefill_ms=prefill, first_decode_ms=first, decode_complete_ms=decode,
                    decode_max_gap_ms=max(gaps), joint_ms=max(prefill, decode))

    def sample(self, prefill_graph, address, replay_count):
        samples = [self.one_wave(prefill_graph, address) for _ in range(replay_count)]
        return {key: median(row[key] for row in samples) for key in samples[0]}
