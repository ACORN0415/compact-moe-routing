"""bench_aten_model with a fixed list of experts implementations (the 3080 aten-model.csv / aten-model-train.csv had no batched_mm)."""
import sys
from experiments.compact_moe_route import bench_aten_model as m
m.NAMES = tuple(sys.argv.pop(1).split(","))
m.main()
