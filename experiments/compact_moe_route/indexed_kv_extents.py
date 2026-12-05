"""Page-aligned variable-size KV extents with stable addresses for CUDA Graphs."""

from itertools import accumulate
from math import lcm, prod
from operator import mul

import torch

from experiments.compact_moe_route.indexed_kv_storage import OverflowCapacityError


def ceil_pages(elements, page_elements):
    return (elements + page_elements - 1) // page_elements


def contiguous_strides(shape):
    return tuple(reversed(tuple(accumulate(reversed(shape[1:]), mul, initial=1))))


def extent_budget(slots, short_shape, long_shape, reference_longs, page_elements):
    home_elements = prod(short_shape)
    home_pages = ceil_pages(slots * home_elements, page_elements)
    layer_elements = prod(long_shape[1:])
    long_home_layers = home_elements // layer_elements
    max_tail_pages = ceil_pages((long_shape[0] - long_home_layers) * layer_elements, page_elements)
    return home_pages, home_pages + reference_longs * max_tail_pages


def coalesce(extents):
    merged = []
    for base, length in sorted(extents):
        if not length:
            continue
        if merged and merged[-1][0] + merged[-1][1] == base:
            previous, size = merged[-1]
            merged[-1] = (previous, size + length)
        else:
            merged.append((base, length))
    return merged


class ExtentPool:
    """First-fit contiguous leases. Only the owning, joined request can release its pages."""

    def __init__(self, pages):
        self.pages = pages
        self.free = [(0, pages)]
        self.peak_used = 0
        self.used = 0

    def fits(self, pages):
        return any(length >= pages for _, length in self.free)

    def reserve(self, page, pages):
        for index, (start, length) in enumerate(self.free):
            end = start + length
            stop = page + pages
            if start <= page and stop <= end:
                remainders = [(start, page - start), (stop, end - stop)]
                self.free[index:index + 1] = [(base, count) for base, count in remainders if count]
                self.used += pages
                self.peak_used = max(self.peak_used, self.used)
                return page
        raise OverflowCapacityError("No contiguous KV extent can hold the request")

    def take(self, pages, *, high=False, best_fit=False):
        fits = [(start, length) for start, length in self.free if pages <= length]
        if not fits:
            raise OverflowCapacityError("No contiguous KV extent can hold the request")
        if best_fit:
            start, length = min(fits, key=lambda item: (item[1], item[0]))
        else:
            start, length = fits[-1] if high else fits[0]
        return self.reserve(start + length - pages if high else start, pages)

    def pair(self, left, right):
        candidates = [(left_space + right_space, begin, end)
                      for begin, left_space in self.free if left <= left_space
                      for end, right_space in self.free if right <= right_space and end != begin]
        if not candidates:
            return None
        _, begin, end = min(candidates)
        return begin, end

    def release(self, start, pages):
        self.used -= pages
        self.free = coalesce([*self.free, (start, pages)])


class VariableKVStorage:
    """Use private home slots and pooled tails, or allocate each complete KV in the same byte budget."""

    def __init__(self, slots, short, short_shape, long_shape, lengths, steps, reference_longs, dtype, device, *,
                 layout, page_bytes=64 * 1024, placement="first_fit"):
        self.short = short
        self.layout = layout
        element_bytes = dtype.itemsize
        self.page_elements = page_bytes // element_bytes
        self.placement = placement
        home_elements = prod(short_shape)
        home_pages, total_pages = extent_budget(slots, short_shape, long_shape, reference_longs, self.page_elements)
        self.backing = torch.empty(total_pages * self.page_elements, device=device, dtype=dtype)
        pool_offset = home_pages if layout == "split_extents" else 0
        self.tail_backing = self.backing[pool_offset * self.page_elements:]
        self.pool = ExtentPool(total_pages - pool_offset)
        self.assignments = [None] * slots
        self.leases = [()] * slots
        self.sizes = [None] * slots
        self.extent_pages = {}
        self.extent_parts = {}
        self.views = {}
        self.admissions = self.two_extent_admissions = 0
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
                if layout == "split_on_fragmentation" and home_layers < shape[0]:
                    home, left = self.extent_view((home_layers, *shape[1:]))
                    tail, right = self.extent_view((shape[0] - home_layers, *shape[1:]))
                    if left + right != pages:
                        raise ValueError("The home KV layer boundary must be page-aligned for this comparison")
                    self.extent_parts[size] = left, right
                    self.views[size] = home, tail
                elif layout in ("whole_extents_matched", "whole_extents_compact") and home_layers < shape[0]:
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
        return not pages or self.pool.fits(pages) or (
            size in self.extent_parts and self.pool.pair(*self.extent_parts[size]) is not None
        ) or (self.layout == "whole_extents_compact" and self.relocation_plan(size) is not None)

    def relocation_plan(self, size):
        needed = self.extent_pages[size]
        candidates = []
        for slot, leases in enumerate(self.leases):
            if not leases:
                continue
            (source, pages), = leases
            for hole, (start, length) in enumerate(self.pool.free):
                if length < pages:
                    continue
                keep = self.pool.free[:hole] + self.pool.free[hole + 1:]
                remaining = length - pages
                for target, tail in ((start, start + pages), (start + remaining, start)):
                    possible = coalesce([*keep, (source, pages), (tail, remaining)])
                    if any(count >= needed for _, count in possible):
                        candidates.append((pages, slot, source, target))
        return min(candidates, default=None)

    def reserve_relocation(self, size):
        if self.layout != "whole_extents_compact" or self.pool.fits(self.extent_pages[size]):
            return None
        plan = self.relocation_plan(size)
        if plan is not None:
            pages, _, _, target = plan
            self.pool.reserve(target, pages)
        return plan

    def finish_relocation(self, plan):
        pages, slot, source, target = plan
        self.pool.release(source, pages)
        self.assignments[slot] = target
        self.leases[slot] = ((target, pages),)

    def assign(self, slot, size):
        if self.sizes[slot] is not None:
            raise RuntimeError("Release an occupied request before reassigning its KV")
        pages = self.extent_pages[size]
        overflow = None
        leases = ()
        if size in self.extent_parts and not self.pool.fits(pages):
            pair = self.pool.pair(*self.extent_parts[size])
            if pair is None:
                raise OverflowCapacityError("Neither one nor two free extents can hold the request")
            page, overflow = pair
            leases = tuple(zip(pair, self.extent_parts[size], strict=True))
            for begin, length in leases:
                self.pool.reserve(begin, length)
            self.two_extent_admissions += 1
        else:
            high = ((self.placement == "two_ended" and size <= self.short)
                    or (self.placement == "alternating" and self.admissions % 2 == 1)
                    or (self.placement == "slot_ends" and slot % 2 == 1))
            page = self.pool.take(pages, high=high, best_fit=self.placement == "best_fit") if pages else None
            if page is not None:
                leases = ((page, pages),)
            if self.views[size][1] is not None:
                overflow = page + self.extent_parts[size][0] if size in self.extent_parts else page
        self.assignments[slot], self.sizes[slot] = page, size
        self.leases[slot] = leases
        self.admissions += 1
        return overflow

    def release(self, slot):
        for begin, length in self.leases[slot]:
            self.pool.release(begin, length)
        self.assignments[slot], self.sizes[slot] = None, None
        self.leases[slot] = ()

    def home_index(self, slot):
        return slot if self.layout == "split_extents" else self.assignments[slot]

    def graph_storage(self, size):
        return self.views[size]

    def poison(self, slot, size, overflow):
        home, tail = self.graph_storage(size)
        home[self.home_index(slot)].fill_(float("nan"))
        if tail is not None:
            tail[overflow].fill_(float("nan"))


class LayerPageStorage:
    """Allocate only complete KV layers. Every leased page can also store prefill scratch."""

    def __init__(self, slots, short, short_shape, long_shape, lengths, steps, reference_longs,
                 dtype, device, *, intermediate, panel, max_runs, page_bytes):
        self.short = short
        self.page_bytes = page_bytes
        self.stride = page_bytes // dtype.itemsize
        self.layers = long_shape[0]
        self.max_runs = max_runs or self.layers
        alignment = lcm(self.stride, intermediate, panel)
        _, budget = extent_budget(slots, short_shape, long_shape, reference_longs, self.stride)
        self.pool = ExtentPool(budget)
        self.backing = torch.empty(budget * self.stride, device=device, dtype=dtype)
        self.layer_quanta = {}
        self.extent_pages = {}
        self.extents = [()] * slots
        self.sizes = [None] * slots
        self.views = {}
        self.admission_runs = []
        for size in set(lengths):
            shape = (*long_shape[1:-2], size + steps, long_shape[-1])
            page_elements = ceil_pages(prod(shape), alignment) * alignment
            quanta = page_elements // self.stride
            self.layer_quanta[size] = quanta
            self.extent_pages[size] = self.layers * quanta
            if self.extent_pages[size] > budget:
                raise OverflowCapacityError("The layer-aligned pool cannot hold a single request")
            starts = budget - quanta + 1
            bank = self.backing.as_strided((starts, page_elements), (self.stride, 1))
            destinations = bank[:, :prod(shape)].unflatten(1, shape)
            self.views[size] = bank, destinations

    @property
    def nbytes(self):
        return self.backing.nbytes

    def plan(self, size):
        layer_quanta = self.layer_quanta[size]
        full = self.extent_pages[size]
        for start, length in self.pool.free:
            if length >= full:
                return ((start, full),)
        if self.max_runs == 1:
            return ()
        holes = sorted(((start, length // layer_quanta) for start, length in self.pool.free
                        if length >= layer_quanta), key=lambda item: (-item[1], item[0]))
        remaining = self.layers
        leases = []
        for start, capacity in holes[:self.max_runs]:
            count = min(capacity, remaining)
            leases.append((start, count * layer_quanta))
            remaining -= count
            if remaining == 0:
                return tuple(leases)
        return ()

    def can_admit(self, size):
        return bool(self.plan(size))

    def capacity(self, size):
        return sum(length // self.layer_quanta[size] for _, length in self.pool.free)

    def reserve_relocation(self, size):
        return None

    def assign(self, slot, size):
        if self.sizes[slot] is not None:
            raise ValueError("The slot already has layer pages")
        leases = self.plan(size)
        if not leases:
            raise OverflowCapacityError("No layer-page placement fits the request")
        for start, count in leases:
            self.pool.reserve(start, count)
        self.extents[slot] = leases
        self.sizes[slot] = size
        self.admission_runs.append(len(leases))
        return tuple(page for start, count in leases for page in range(start, start + count, self.layer_quanta[size]))

    def release(self, slot):
        for start, count in self.extents[slot]:
            self.pool.release(start, count)
        self.extents[slot], self.sizes[slot] = (), None

    def poison(self, slot, size, pages):
        if self.sizes[slot] != size or len(pages) != self.layers:
            raise ValueError("The poison must use a live owner and its original page count")
        destinations = self.views[size][1]
        for page in pages:
            destinations[page].fill_(float("nan"))
