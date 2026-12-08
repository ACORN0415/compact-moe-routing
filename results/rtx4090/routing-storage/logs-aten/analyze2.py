import csv, statistics
from collections import defaultdict
from pathlib import Path
R = Path('/home/devel/Projects/compact-moe-routing/results')
D = {'3080': R/'rtx3080/routing-storage', '4090': R/'rtx4090/routing-storage'}
def load(gpu, name):
    p = D[gpu]/name
    return list(csv.DictReader(p.open())) if p.exists() else []
def rng(v, f='{:.3f}'):
    v = [float(x) for x in v]
    if not v: return '-'
    a, b = f.format(min(v)), f.format(max(v))
    return a if a == b else a+'–'+b
def layer(name, skip=()):
    print(f'\n## {name}\ncase | method | 3080 layer ratio | 4090 layer ratio | 3080 route ratio | 4090 route ratio | 3080 base/own layer ms | 4090 layer ms | 3080 route us | 4090 route us | peak MiB 3080 | 4090 | 4090 maxQ3 | bitwise 3080/4090')
    g = defaultdict(lambda: defaultdict(list))
    for gpu in D:
        for r in load(gpu, name):
            g[r['model'], int(r['tokens']), int(r['hidden']), r['method']][gpu].append(r)
    for k in sorted(g):
        if k[3] in skip: continue
        a, b = g[k]['3080'], g[k]['4090']
        c = lambda rows, col, f='{:.3f}', s=1: rng([float(r[col])*s for r in rows], f)
        print(f"{k[0]} {k[1]} h{k[2]} | {k[3]} | {c(a,'layer_ratio')} | {c(b,'layer_ratio')} | {c(a,'route_ratio')} | {c(b,'route_ratio')} | {c(a,'layer_us','{:.2f}',1e-3)} | {c(b,'layer_us','{:.2f}',1e-3)} | {c(a,'route_us','{:.0f}')} | {c(b,'route_us','{:.0f}')} | {c(a,'layer_peak_bytes','{:.1f}',1/2**20)} | {c(b,'layer_peak_bytes','{:.1f}',1/2**20)} | {max([float(r['layer_q3']) for r in b], default=0):.3f} | {sum(r['bitwise_reference']=='True' for r in a)}/{len(a)} {sum(r['bitwise_reference']=='True' for r in b)}/{len(b)}")
for n in ('aten-layer-nosync.csv', 'aten-layer-real-nosync.csv', 'aten-layer-split.csv', 'aten-layer-map-combine.csv', 'aten-layer-map-combine-large.csv',
          'aten-layer-partition-nosync.csv', 'aten-layer-decode-nosync.csv', 'aten-layer-vs-transformers.csv', 'aten-layer-vs-transformers-decode.csv'):
    layer(n)
for f in sorted(D['4090'].glob('aten-layer-large-h*.csv')): layer(f.name)
for n in ('aten-layer-backward.csv', 'aten-layer-backward-12288.csv'):
    print(f'\n## {n}\ncase | method | step ratio 3080 | 4090 | step ms 3080 | 4090 | peak MiB 3080 | 4090 | 4090 maxQ3 | in-grad max diff 3080/4090 | probs rel 3080/4090')
    g = defaultdict(lambda: defaultdict(list))
    for gpu in D:
        for r in load(gpu, n): g[r['model'], int(r['tokens']), r['method']][gpu].append(r)
    for k in sorted(g):
        a, b = g[k]['3080'], g[k]['4090']
        c = lambda rows, col, f='{:.3f}', s=1: rng([float(r[col])*s for r in rows], f)
        m = lambda rows, col: max([float(r[col]) for r in rows], default=0)
        print(f"{k[0]} {k[1]} | {k[2]} | {c(a,'step_ratio')} | {c(b,'step_ratio')} | {c(a,'step_us','{:.2f}',1e-3)} | {c(b,'step_us','{:.2f}',1e-3)} | {c(a,'step_peak_bytes','{:.1f}',1/2**20)} | {c(b,'step_peak_bytes','{:.1f}',1/2**20)} | {m(b,'step_q3'):.3f} | {m(a,'input_grad_max_abs_diff'):.3g}/{m(b,'input_grad_max_abs_diff'):.3g} | {m(a,'probs_grad_max_rel_diff'):.3g}/{m(b,'probs_grad_max_rel_diff'):.3g}")
def model(n):
    print(f'\n## {n}\nshape | impl | 3080 ms | 4090 ms | 3080 ratio to grouped_mm (q1–q3) | 4090 ratio (q1–q3) | peak MiB 3080 | 4090 | logit diff to eager 3080/4090 (max logit) | next token 3080/4090')
    g = defaultdict(dict)
    for gpu in D:
        for r in load(gpu, n): g[r['kind'], int(r['batch']), int(r['tokens']), r['implementation']][gpu] = r
    for k, v in g.items():
        a, b = v.get('3080'), v.get('4090')
        f = lambda r, col, s=1, fm='{:.1f}': fm.format(float(r[col])*s) if r else '-'
        q = lambda r: f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})" if r else '-'
        print(f"{k[0]} {k[1]}x{k[2]} | {k[3]} | {f(a,'forward_us',1e-3)} | {f(b,'forward_us',1e-3)} | {q(a)} | {q(b)} | {f(a,'forward_peak_bytes',1/2**20)} | {f(b,'forward_peak_bytes',1/2**20)} | {f(a,'logits_max_abs_diff_to_eager',1,'{:.2f}')}/{f(b,'logits_max_abs_diff_to_eager',1,'{:.2f}')} ({f(a,'logits_max_abs')}/{f(b,'logits_max_abs')}) | {a and a['next_token_agrees']}/{b and b['next_token_agrees']}")
for n in ('aten-model.csv', 'aten-model-batched.csv', 'aten-model-split.csv'): model(n)
def generic(n, keys, cols):
    print(f'\n## {n}\n' + ' | '.join(['gpu'] + keys + cols))
    for gpu in D:
        for r in load(gpu, n):
            out = []
            for c in cols:
                v = r.get(c, '')
                try: out.append(f'{float(v):.4g}')
                except ValueError: out.append(v)
            print(' | '.join([gpu] + [r[k] for k in keys] + out))
generic('aten-model-train.csv', ['batch', 'tokens', 'implementation'], ['step_us', 'ratio_to_grouped_mm', 'grouped_q1', 'grouped_q3', 'step_peak_bytes', 'loss', 'grad_rel_l2_to_eager', 'gpu_start', 'gpu_end'])
generic('aten-model-generate.csv', ['batch', 'implementation'], ['generate_us', 'tokens_per_second', 'ratio_to_grouped_mm', 'grouped_q1', 'grouped_q3', 'sequences_equal_to_eager', 'first_difference', 'gpu_start', 'gpu_end'])
generic('aten-train-capacity.csv', ['batch', 'length', 'implementation'], ['ran', 'model_and_gradient_bytes', 'step_peak_bytes', 'moe_retained_bytes', 'attention_retained_bytes', 'step_ms', 'loss', 'grad_rel_l2', 'peak_ratio_to_grouped_mm', 'time_ratio_to_grouped_mm', 'gpu'])
print('\n## aten-fp32-reference.csv (median over prompts; min–max)')
for gpu in D:
    g = defaultdict(list)
    for r in load(gpu, 'aten-fp32-reference.csv'): g[r['length'], r['implementation'], r['dtype']].append(r)
    for k, v in sorted(g.items()):
        cols = ['loss_abs_diff', 'logits_rel_l2', 'argmax_agreement', 'grad_rel_l2_layer0', 'grad_rel_l2_layer12', 'grad_rel_l2_layer23']
        print(f'{gpu} | {" ".join(k)} | n={len(v)} | ' + ' | '.join(f"{c}={statistics.median(float(r[c]) for r in v):.4g} [{min(float(r[c]) for r in v):.3g}–{max(float(r[c]) for r in v):.3g}]" for c in cols))
print('\n## aten-segments-stress.csv')
for gpu in D:
    rows = load(gpu, 'aten-segments-stress.csv')
    print(gpu, 'cases', len(rows), 'passed', sum(r['passed'] == 'True' for r in rows))
print('\n## telemetry in 4090 CSVs (own-process GPU util at start/end of timing loops)')
for f in sorted(D['4090'].glob('aten-*.csv')):
    rows = list(csv.DictReader(f.open()))
    u = [int(x.split('/')[0]) for r in rows for c in ('gpu_start', 'gpu_end', 'gpu') if r.get(c) for x in [r[c]]]
    if u: print(f.name, min(u), max(u))
