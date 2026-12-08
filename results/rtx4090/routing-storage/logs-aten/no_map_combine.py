"""Run bench_aten_layer as on a fork build without torch._moe_map_combine (section 47's --split)."""
import runpy, torch
del torch._moe_map_combine
runpy.run_module("experiments.compact_moe_route.bench_aten_layer", run_name="__main__")
