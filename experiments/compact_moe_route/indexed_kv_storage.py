"""Contiguous per-layer request KV storage with owned overflow slots."""

from dataclasses import dataclass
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
            self.release(slot)
            return None
        if existing is not None:
            return existing
        if not self.free:
            raise OverflowCapacityError("All long-context KV slots are occupied")
        new = min(self.free)
        self.free.remove(new)
        self.assignments[slot] = new
        return new

    def release(self, slot):
        existing = self.assignments[slot]
        if existing is not None:
            self.assignments[slot] = None
            self.free.add(existing)

    def graph_storage(self, size):
        return (self.short_view, None) if size == self.short else (self.long_view, self.overflow)

    def poison(self, slot, size, overflow):
        home, tail = self.graph_storage(size)
        home[slot].fill_(float("nan"))
        if overflow is not None:
            tail[overflow].fill_(float("nan"))

    def graph_overflow_slot(self, slot, assigned):
        return slot if assigned is not None and self.dense else assigned


@dataclass(frozen=True)
class WholeKVSlot:
    wide: bool
    index: int


class WholeKVStorage:
    """Use short and long whole-request banks, compacting a short survivor on promotion."""

    def __init__(self, slots, short, short_shape, long_shape, long_slots, dtype, device):
        self.short = short
        self.narrow = torch.empty((slots - long_slots, *short_shape), device=device, dtype=dtype)
        self.wide = torch.empty((long_slots, *long_shape), device=device, dtype=dtype)
        self.short_in_wide = self.wide.flatten(1)[:, :prod(short_shape)].unflatten(1, short_shape)
        self.free = {False: set(range(len(self.narrow))), True: set(range(len(self.wide)))}
        self.sizes = [None] * slots
        self.locations = [None] * slots
        self.active_longs = 0
        self.shorts_in_wide = set()

    @property
    def nbytes(self):
        return self.narrow.nbytes + self.wide.nbytes

    def allocate(self, wide):
        index = min(self.free[wide])
        self.free[wide].remove(index)
        return WholeKVSlot(wide, index)

    def release(self, slot):
        existing = self.locations[slot]
        if existing is not None:
            self.free[existing.wide].add(existing.index)
            self.shorts_in_wide.discard(slot)
            self.active_longs -= self.sizes[slot] != self.short
            self.sizes[slot] = self.locations[slot] = None

    def assign(self, slot, size):
        old = self.locations[slot]
        long_request = size != self.short
        was_long = self.sizes[slot] is not None and self.sizes[slot] != self.short
        active_longs = self.active_longs + long_request - was_long
        if active_longs > len(self.wide):
            raise OverflowCapacityError("All long-context KV slots are occupied")
        if old is not None:
            self.free[old.wide].add(old.index)
            self.shorts_in_wide.discard(slot)
        relocation = None
        if long_request and not self.free[True]:
            other = min(self.shorts_in_wide)
            source = self.locations[other]
            target = self.allocate(False)
            relocation = other, source, target
            self.free[True].add(source.index)
            self.locations[other] = target
            self.shorts_in_wide.remove(other)
        wide_bank = long_request or not self.free[False]
        location = self.allocate(wide_bank)
        if not long_request and wide_bank:
            self.shorts_in_wide.add(slot)
        self.sizes[slot], self.locations[slot] = size, location
        self.active_longs = active_longs
        return location, relocation

    def graph_storage(self, size, wide):
        if size != self.short:
            return self.wide
        return self.short_in_wide if wide else self.narrow

    def view(self, size, location):
        return self.graph_storage(size, location.wide)[location.index]
