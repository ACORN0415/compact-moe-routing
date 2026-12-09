"""Stage 5: how fragile is sequence 8's top token? The same decode step on KV caches prefilled by
different implementations (the benchmark always prefills with eager), plus the token texts."""
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import BF16_NAMES, MODEL, decode, load, use  # noqa: E402

torch.set_grad_enabled(False)
model, stream = load()
tok = AutoTokenizer.from_pretrained(MODEL)
ids = stream[: 16 * 513].view(16, 513)
print("token 432 =", repr(tok.decode([432])), "| token 810 =", repr(tok.decode([810])))
print("sequence 8 context tail:", repr(tok.decode(ids[8, 490:513].tolist())), "| true next token:", repr(tok.decode([int(stream[16 * 513 - 513 * 7])])))
print("prefill_impl decode_impl  logit[432] logit[810]  argmax  flips_vs_eager_decode(16 seq)")
for prefill in ("eager", "grouped_mm", "moe_checkpoint"):
    use(model, prefill)
    cache = model(ids[:, :512], use_cache=True).past_key_values
    base = decode(model, "eager", ids, cache).logits[:, -1].float()
    for name in BF16_NAMES:
        o = decode(model, name, ids, cache).logits[:, -1].float()
        print(f"{prefill:14s} {name:17s} {float(o[8, 432]):.4f} {float(o[8, 810]):.4f} {int(o[8].argmax()):5d} "
              f"{int((o.argmax(-1) != base.argmax(-1)).sum())}")
