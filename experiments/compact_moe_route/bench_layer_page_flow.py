"""Capture layer groups that borrow from the same request's unwritten KV pages."""

from dataclasses import dataclass
from time import perf_counter

import torch
from transformers.cache_utils import Cache
from transformers.masking_utils import create_causal_mask

from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache
from experiments.compact_moe_route.bench_kv_graph_indexed import IndexedPrefillLayer
from experiments.compact_moe_route.bench_layer_pages import PageLifetime, PagedPrefill
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance


@dataclass
class GroupedPrefill(PagedPrefill):
    graphs: tuple = ()

    def prepare(self, index, prompt):
        with torch.cuda.stream(self.stream):
            self.table.copy_(self.indices[index])
            self.prompt.copy_(prompt)

    def outputs(self, index, length):
        first_page, *rest = self.memberships[index]
        cache = bind_cache(self.destinations[first_page:first_page + 1], length,
                           (self.destinations[page] for page in rest))
        with torch.cuda.stream(self.stream):
            return self.first.clone(), Cohort(self.token.clone(), cache)

    def replay(self, index, prompt, length, overflow_index=None):
        if prompt.shape != self.prompt.shape or length != self.prompt.shape[-1] or overflow_index is not None:
            raise ValueError("Use the captured prompt length and a preassigned KV page lease")
        self.prepare(index, prompt)
        with torch.cuda.stream(self.stream):
            for graph in self.graphs:
                graph.replay()
        return self.outputs(index, length)


def capture_grouped(model, path, lane, layers_per_graph):
    main = torch.cuda.current_stream()
    lane.stream.wait_stream(main)
    with torch.cuda.stream(lane.stream):
        lane.table.copy_(lane.indices[0])
        for _ in range(3):
            warm, first = lane.compute(model, path)
            logits_shape, token_shape = first.shape, warm.token.shape
            del warm, first
    lane.stream.synchronize()
    lane.first = torch.empty(logits_shape, dtype=model.dtype, device=model.device)
    lane.token = torch.empty(token_shape, dtype=torch.int64, device=model.device)
    lane.stream.wait_stream(main)
    core = model.model
    granite = model.config.model_type == "granitemoe"
    arena = PageLifetime(lane.bank, lane.table, lane.stream)
    cache = Cache(layers=[IndexedPrefillLayer(lane.destinations, lane.table[layer], None, arena, layer)
                          for layer in range(lane.table.numel())])
    path.use_prefill, path.arena = True, arena
    pool = torch.cuda.graph_pool_handle()
    graphs = []
    for start in range(0, len(core.layers), layers_per_graph):
        stop = min(start + layers_per_graph, len(core.layers))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=lane.stream, pool=pool):
            if start == 0:
                hidden = core.embed_tokens(lane.prompt)
                positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
                mask = create_causal_mask(config=core.config, inputs_embeds=hidden, attention_mask=None,
                                          past_key_values=cache, position_ids=positions)
                if granite:
                    hidden = hidden * core.embedding_multiplier
                rotary = core.rotary_emb(hidden, positions)
            for layer in core.layers[start:stop]:
                hidden = layer(hidden, position_embeddings=rotary, attention_mask=mask,
                               position_ids=positions, past_key_values=cache, use_cache=True)
            if stop == len(core.layers):
                result = model.lm_head(core.norm(hidden)[:, -1:, :])
                if granite:
                    result = result / model.config.logits_scaling
                lane.first.copy_(result)
                lane.token.copy_(result.argmax(dim=-1))
                del result, hidden, positions, rotary, mask
        graphs.append(graph)
    lane.graphs = tuple(graphs)


def submit_groups(lanes, index, dependencies, done):
    for lane, event in zip(lanes, done, strict=True):
        with torch.cuda.stream(lane.stream):
            for previous in dependencies:
                lane.stream.wait_event(previous)
            lane.graphs[index].replay()
            event.record()


def replay_with_group_limit(lanes, memberships, prompts, incumbent, model, peer, *, steps, ahead, barrier, verify):
    depth = len(lanes[0].graphs)
    if len({id(lane) for lane in lanes}) != len(lanes) or any(len(lane.graphs) != depth for lane in lanes):
        raise ValueError("Use independent lanes with the same number of groups")
    if steps < depth or ahead < 1:
        raise ValueError("Every layer group needs a following decode and at least one group in flight")
    main = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    decoded = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    ready = [torch.cuda.Event(enable_timing=True) for _ in lanes]
    group_events = [[torch.cuda.Event() for _ in lanes] for _ in range(depth)]
    outputs = [] if verify else None
    old_token = incumbent.token
    begin = perf_counter()
    start.record()
    peer.wait_event(start)
    for lane, membership, prompt in zip(lanes, memberships, prompts, strict=True):
        lane.stream.wait_event(start)
        lane.prepare(membership, prompt)

    for index, events in enumerate(group_events):
        prerequisites = ()
        if index >= ahead:
            prerequisites = (decoded[index - ahead],)
        submit_groups(lanes, index, prerequisites, events)
        with torch.cuda.stream(peer):
            if barrier and index:
                for previous in group_events[index - 1]:
                    peer.wait_event(previous)
            output = advance(model, incumbent)
            decoded[index].record()
            if verify:
                outputs.append((incumbent.token, output))

    states = []
    for lane, membership, prompt, event in zip(lanes, memberships, prompts, ready, strict=True):
        states.append(lane.outputs(membership, prompt.shape[-1]))
        event.record(lane.stream)
    with torch.cuda.stream(peer):
        if barrier:
            for previous in group_events[-1]:
                peer.wait_event(previous)
        for event in decoded[depth:]:
            output = advance(model, incumbent)
            event.record()
            if verify:
                outputs.append((incumbent.token, output))
    for event in (*ready, decoded[-1]):
        main.wait_event(event)
    main.synchronize()
    wall_ms = (perf_counter() - begin) * 1000
    del old_token
    return (states, outputs, tuple(start.elapsed_time(event) for event in decoded),
            tuple(start.elapsed_time(event) for event in ready), wall_ms)
