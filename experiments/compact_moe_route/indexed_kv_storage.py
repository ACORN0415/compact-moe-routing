"""Contiguous per-layer request KV storage with owned overflow slots."""

from math import prod

import torch


class OverflowCapacityError(RuntimeError):
    pass


class SplitKVStorage:
    """Bind a request to private home KV and optional exclusive pooled overflow."""

    def __init__(self, slot_count, short, short_shape, long_shape, overflow_slots, dtype, device, *, dense):
        self.short = short
        self.dense = dense
        layers, *layer_shape = long_shape
        home_layers = prod(short_shape) // prod(layer_shape)
        if not 0 < home_layers < layers:
            raise ValueError("The short backing must hold a proper prefix of complete long KV layers")
        home_shape = (home_layers, *layer_shape)
        overflow_shape = (layers - home_layers, *layer_shape)
        if dense:
            self.backing = torch.empty((slot_count, *long_shape), device=device, dtype=dtype)
            self.long_view = self.backing[:, :home_layers]
            self.overflow = self.backing[:, home_layers:]
            self.short_view = self.backing.flatten(1)[:, :prod(short_shape)].unflatten(1, short_shape)
        else:
            self.backing = torch.empty((slot_count, *short_shape), device=device, dtype=dtype)
            self.overflow = self.backing.new_empty((overflow_slots, *overflow_shape))
            self.short_view = self.backing
            self.long_view = self.backing.flatten(1)[:, :prod(home_shape)].unflatten(1, home_shape)
        self.assignments = [None] * slot_count
        self.free = set(range(overflow_slots))

    @property
    def nbytes(self):
        return self.backing.nbytes + (0 if self.dense else self.overflow.nbytes)

    def assign(self, slot, size):
        existing = self.assignments[slot]
        if size == self.short:
            if existing is not None:
                self.assignments[slot] = None
                self.free.add(existing)
            return None
        if existing is not None:
            return existing
        if not self.free:
            raise OverflowCapacityError("All long-context KV slots are occupied")
        new = min(self.free)
        self.free.remove(new)
        self.assignments[slot] = new
        return new

    def graph_storage(self, size):
        return (self.short_view, None) if size == self.short else (self.long_view, self.overflow)

    def poison(self, slot, size, overflow):
        home, tail = self.graph_storage(size)
        home[slot].fill_(float("nan"))
        if overflow is not None:
            tail[overflow].fill_(float("nan"))

    def graph_overflow_slot(self, slot, assigned):
        return slot if assigned is not None and self.dense else assigned
