"""Page-aligned variable-size KV extents with stable addresses for CUDA Graphs."""

from itertools import accumulate
from math import prod
from operator import mul

import torch

from experiments.compact_moe_route.indexed_kv_storage import OverflowCapacityError


def ceil_pages(elements, page_elements):
    return (elements + page_elements - 1) // page_elements


def contiguous_strides(shape):
    return tuple(reversed(tuple(accumulate(reversed(shape[1:]), mul, initial=1))))


class ExtentPool:
    """First-fit contiguous leases. Only the owning, joined request can release its pages."""

    def __init__(self, pages):
        self.pages = pages
        self.free = [(0, pages)]
        self.peak_used = 0
        self.used = 0

    def fits(self, pages):
        return any(length >= pages for _, length in self.free)

    def take(self, pages):
        for index, (start, length) in enumerate(self.free):
            if pages <= length:
                self.free[index:index + 1] = [(start + pages, length - pages)] if pages < length else []
                self.used += pages
                self.peak_used = max(self.peak_used, self.used)
                return start
        raise OverflowCapacityError("No contiguous KV extent can hold the request")

    def release(self, start, pages):
        self.used -= pages
        merged = []
        for base, length in sorted([*self.free, (start, pages)]):
            if merged and merged[-1][0] + merged[-1][1] == base:
                previous, size = merged[-1]
                merged[-1] = (previous, size + length)
            else:
                merged.append((base, length))
        self.free = merged


class VariableKVStorage:
    """Use private home slots and pooled tails, or allocate each complete KV in the same byte budget."""

    def __init__(self, slots, short, short_shape, long_shape, lengths, steps, reference_longs, dtype, device, *,
                 layout):
        self.short = short
        self.layout = layout
        element_bytes = dtype.itemsize
        self.page_elements = (64 * 1024) // element_bytes
        home_elements = prod(short_shape)
        home_pages = ceil_pages(slots * home_elements, self.page_elements)
        long_home_layers = home_elements // prod(long_shape[1:])
        max_tail_pages = ceil_pages((long_shape[0] - long_home_layers) * prod(long_shape[1:]), self.page_elements)
        total_pages = home_pages + reference_longs * max_tail_pages
        self.backing = torch.empty(total_pages * self.page_elements, device=device, dtype=dtype)
        pool_offset = home_pages if layout == "split_extents" else 0
        self.tail_backing = self.backing[pool_offset * self.page_elements:]
        self.pool = ExtentPool(total_pages - pool_offset)
        self.assignments = [None] * slots
        self.sizes = [None] * slots
        self.extent_pages = {}
        self.views = {}
        for size in set(lengths):
            shape = (*long_shape[:-2], size + steps, long_shape[-1])
            home_layers = min(shape[0], home_elements // prod(shape[1:]))
            if layout == "split_extents":
                home_shape = (home_layers, *shape[1:])
                home = self.backing.as_strided(
                    (slots, *home_shape), (home_elements, *contiguous_strides(home_shape)),
                )
                if home_layers == shape[0]:
                    self.views[size], self.extent_pages[size] = (home, None), 0
                    continue
                tail_shape = (shape[0] - home_layers, *shape[1:])
                tail, pages = self.extent_view(tail_shape)
                self.views[size] = home, tail
            else:
                whole, pages = self.extent_view(shape)
                if layout == "whole_extents_matched" and home_layers < shape[0]:
                    self.views[size] = whole[:, :home_layers], whole[:, home_layers:]
                else:
                    self.views[size] = whole, None
            self.extent_pages[size] = pages

    @property
    def nbytes(self):
        return self.backing.nbytes

    @property
    def page_bytes(self):
        return self.page_elements * self.backing.element_size()

    def extent_view(self, shape):
        pages = ceil_pages(prod(shape), self.page_elements)
        starts = self.pool.pages - pages + 1
        if starts <= 0:
            raise OverflowCapacityError("KV pool is too small for a request of this shape")
        return self.tail_backing.as_strided(
            (starts, *shape), (self.page_elements, *contiguous_strides(shape)),
        ), pages

    def can_admit(self, size):
        pages = self.extent_pages[size]
        return not pages or self.pool.fits(pages)

    def assign(self, slot, size):
        if self.sizes[slot] is not None:
            raise RuntimeError("Release an occupied request before reassigning its KV")
        pages = self.extent_pages[size]
        page = self.pool.take(pages) if pages else None
        self.assignments[slot], self.sizes[slot] = page, size
        return page if self.views[size][1] is not None else None

    def release(self, slot):
        page, size = self.assignments[slot], self.sizes[slot]
        if page is not None:
            self.pool.release(page, self.extent_pages[size])
        self.assignments[slot], self.sizes[slot] = None, None

    def home_index(self, slot):
        return slot if self.layout == "split_extents" else self.assignments[slot]

    def graph_storage(self, size):
        return self.views[size]

    def poison(self, slot, size, overflow):
        home, tail = self.graph_storage(size)
        home[self.home_index(slot)].fill_(float("nan"))
        if tail is not None:
            tail[overflow].fill_(float("nan"))
