"""Finish FC2 by streaming sorted rows into FC1 storage retired by earlier launches."""

from dataclasses import dataclass

import triton

from experiments.claude_grouped_gemm.grouped_gemm import (
    DEFAULT_CONFIG, grouped_gemm_direct, grouped_gemm_direct_kernel, num_row_slots,
)
from src.moe_forward import _combine_kernel


@dataclass(frozen=True)
class TerminalBand:
    column: int
    width: int
    stops: tuple[int, ...]

    @property
    def first_rows(self):
        return self.stops[0]


def terminal_band(rows, intermediate, hidden, panel_cols, block_m, block_n):
    """Keep the original number of FC2 launches or reduce it at the same storage bound."""
    ordinary = triton.cdiv(hidden, panel_cols)
    capacity = rows * panel_cols
    best = None
    for column in range(0, hidden, panel_cols):
        width = hidden - column
        passes = triton.cdiv(width, panel_cols)
        if passes < 2 or column % block_n:
            continue
        first = capacity // width // block_m * block_m
        if not 0 < first < rows:
            continue
        stops = [first]
        retired = first
        while retired < rows:
            limit = first + retired * intermediate // width
            bound = rows if limit >= rows else limit // block_m * block_m
            if bound <= retired:
                break
            stops.append(bound)
            retired = bound
        if retired != rows or len(stops) > passes:
            continue
        panels_before = column // panel_cols
        key = (panels_before + 1, panels_before + len(stops), -first)
        if best is None or key < best[0]:
            best = key, TerminalBand(column, width, tuple(stops))
    if best is None or best[0][0] >= ordinary:
        return None
    return best[1]


def _project_rows(activation, weights, offsets, output, first, end, block_m, block_n):
    rows = end - first
    experts, intermediate, width = weights.shape
    slots = num_row_slots(rows, experts, block_m)
    source = activation[first:end]
    cfg = DEFAULT_CONFIG
    grouped_gemm_direct_kernel[(slots * triton.cdiv(width, block_n),)](
        source, weights, output, offsets, rows, width, intermediate, experts, slots,
        *source.stride(), *weights.stride(), *output.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=cfg["BLOCK_K"],
        BLOCK_E=max(16, triton.next_power_of_2(experts)), GROUP_M=cfg["GROUP_M"],
        SORTED_ROW_START=first, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )


def finish_band(activation, weights, offsets, inverse, probabilities, residual, panel_storage, band,
                panel_cols, block_m, block_n, scale, *, disjoint_storage=None, audit=False):
    """Use only FC1 bytes outside the current input span, with one combine after all writes."""
    rows, intermediate = activation.shape
    width = band.width
    first_rows = band.first_rows
    first_output = panel_storage[:first_rows * width].view(first_rows, width)
    suffix_storage = activation.view(-1) if disjoint_storage is None else disjoint_storage
    suffix_output = suffix_storage[:(rows - first_rows) * width].view(rows - first_rows, width)
    weights = weights[..., band.column:]
    if audit:
        expected = activation.new_empty((rows, width))
        reference_panel = activation.new_empty((rows, panel_cols))
        config = {"BLOCK_M": block_m, "BLOCK_N": block_n}
        for column in range(0, width, panel_cols):
            stop = min(width, column + panel_cols)
            panel = reference_panel[:, :stop - column]
            grouped_gemm_direct(activation, weights[..., column:stop], offsets, out=panel, config=config)
            expected[:, column:stop].copy_(panel)
    first = 0
    for stop in band.stops:
        if first == 0:
            destination = first_output
        else:
            if disjoint_storage is None and (stop - first_rows) * width > first * intermediate:
                raise AssertionError("FC2 writes must end before the current FC1 input span")
            destination = suffix_output[first - first_rows:stop - first_rows]
        _project_rows(activation, weights, offsets, destination, first, stop, block_m, block_n)
        first = stop
    if audit:
        from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal

        assert_bitwise_equal(first_output, expected[:first_rows])
        assert_bitwise_equal(suffix_output, expected[first_rows:])
    destination = residual[:, band.column:]
    count = destination.numel()
    _combine_kernel[(triton.cdiv(count, 256),)](
        first_output, inverse, probabilities, destination, count,
        width, destination.stride(0), width, probabilities.shape[-1], 256,
        residual=destination, RESIDUAL_SCALE=scale, RESIDUAL_STRIDE=destination.stride(0),
        DONATE_RESIDUAL=True, secondary_rows_source=suffix_output, SOURCE_SPLIT_ROWS=first_rows,
    )
