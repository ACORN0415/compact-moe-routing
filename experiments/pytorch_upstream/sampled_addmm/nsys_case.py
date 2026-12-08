"""One sampled_addmm route repeated 50 times, for nsys kernel and memcpy summaries."""
import sys, torch
from bench_sampled_addmm import make
c, a, b = make(4096, 4096, 128, 64, torch.bfloat16, torch.int32, 7, "transposed")
def new(): return torch.sparse.sampled_addmm(c, a, b, beta=0.5, alpha=1.25)
def old():
    r = torch.sparse.sampled_addmm(c.float(), a.float(), b.float(), beta=0.5, alpha=1.25)
    out = c.clone(); out.values().copy_(r.values()); return out
fn = {"new": new, "old": old}[sys.argv[1]]
for _ in range(50):
    fn()
torch.cuda.synchronize()
