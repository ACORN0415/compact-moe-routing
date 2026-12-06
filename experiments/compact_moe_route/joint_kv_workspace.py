"""Plan expert workspace in the future KV ranges of two jointly evaluated requests."""

from dataclasses import dataclass
from itertools import chain, islice
from math import gcd, lcm, prod

from experiments.compact_moe_route.workspace_output import workspace_sizes


def ceil_div(value, unit):
    return (value + unit - 1) // unit


@dataclass(frozen=True)
class ExpertWindow:
    rows: int
    cols: int
    activation_pages: int = 0
    panel_pages: int = 0

    @property
    def pages(self):
        return self.activation_pages + self.panel_pages


@dataclass(frozen=True)
class JointSchedule:
    windows: tuple
    page_elements: int
    workspace_elements: int


def plan_joint_workspace(layers, heads, dim, hidden, intermediate, top_k, suffixes, min_panel, scratch, *, include_peer=True, window_priority="rows"):
    rows = sum(suffixes)
    if min_panel < 1 or hidden % min_panel:
        raise ValueError("The minimum panel width must divide the hidden dimension")
    widths = (min_panel,)
    while widths[-1] < hidden:
        widths += (min(hidden, 2 * widths[-1]),)
    widths = tuple(width for width in reversed(widths) if hidden % width == 0)
    counts = sorted({min(rows, count) for count in (rows, 512, 384, 256, 192, 128, 96, 64, 32, 16, 1)}, reverse=True)
    if window_priority not in ("rows", "launches"):
        raise ValueError("Choose row or launch priority")
    options = [
        (ExpertWindow(count, width), workspace_sizes(count, top_k, intermediate, width))
        for count in counts for width in widths
    ]

    def priority(option):
        window, sizes = option
        if window_priority == "rows":
            return -window.rows, -window.cols
        chunks = ceil_div(rows, window.rows)
        return chunks, chunks * ceil_div(hidden, window.cols), sum(sizes), -window.rows

    options.sort(key=priority)
    fallback, sizes = next(((window, sizes) for window, sizes in options if sum(sizes) <= scratch), (None, ()))
    if fallback is None:
        raise ValueError("External space must fit one expert row window")
    needed = sum(sizes)
    alignment = lcm(intermediate, hidden)
    a, b = (length * dim // alignment for length in suffixes)
    page = gcd(a, b) * alignment
    if not page:
        return JointSchedule((fallback,) * layers, 0, needed)
    donors = suffixes if include_peer else suffixes[:1]
    per_layer = 2 * heads * sum((suffix * dim) // page for suffix in donors)
    borrowed = []
    for window, sizes in options:
        if window == fallback:
            break
        borrowed.append(ExpertWindow(window.rows, window.cols, *(ceil_div(size, page) for size in sizes)))
    windows = tuple(
        next((window for window in borrowed if window.pages <= (layers - layer - 1) * per_layer), fallback)
        for layer in range(layers)
    )
    return JointSchedule(windows, page, needed)


def combined_page_offsets(shapes, prefixes, suffixes, page, layer, count):
    if count == 0:
        return ()
    if page <= 0:
        raise ValueError("A page loan requires positive page size")
    first, second = shapes
    spans = (0, prod(first))
    if first[:4] != second[:4] or first[-1] != second[-1]:
        raise ValueError("Both requests must use the same layer, head, and channel dimensions")
    if not 0 <= layer < first[0]:
        raise ValueError("Invalid layer index")

    def later(shape, base, prefix, suffix):
        layers, pairs, batch, heads, capacity, dim = shape
        if not 0 < prefix < prefix + suffix <= capacity:
            raise ValueError("Invalid KV append slice")
        stride = capacity * dim
        for row in range((layer + 1) * pairs * batch * heads, layers * pairs * batch * heads):
            begin = base + row * stride + prefix * dim
            yield from range(begin, begin + (suffix * dim // page) * page, page)

    offsets = tuple(islice(chain.from_iterable(later(shape, base, prefix, suffix)
                                                for shape, base, prefix, suffix in
                                                zip(shapes, spans, prefixes, suffixes, strict=True)), count))
    if len(offsets) != count:
        raise ValueError("The planned workspace exceeds later layers' KV range")
    return offsets
