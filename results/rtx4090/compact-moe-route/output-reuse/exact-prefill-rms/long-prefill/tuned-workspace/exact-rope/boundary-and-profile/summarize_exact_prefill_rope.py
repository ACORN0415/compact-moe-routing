"""Check identical SDPA launches and attribute rotation and cache-copy kernels."""

import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import sqlite3


def measure(path, mode, layers):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        ranges = db.execute("""
            SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.end IS NOT NULL AND coalesce(n.text,s.value) LIKE 'output-workspace/%'
            ORDER BY n.start
        """).fetchall()
        if len(ranges) != 1:
            raise ValueError(f"Expected one profiled replay in {path}")
        begin,stop,thread,_ = ranges[0]
        calls = db.execute("""
            SELECT correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
            WHERE r.start>=? AND r.end<=? AND r.globalTid=? AND s.value LIKE 'cudaGraphLaunch%'
        """,(begin,stop,thread)).fetchall()
        if len(calls)!=1:
            raise ValueError(f"Expected one CUDA Graph launch in {path}")
        kernels = db.execute("""
            SELECT k.start,k.end,k.streamId,n.value AS name,d.value AS signature,
                   k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON n.id=k.shortName
            JOIN StringIds d ON d.id=k.demangledName
            WHERE k.correlationId=? ORDER BY k.start
        """,calls[0]).fetchall()
        if not kernels or len({r["streamId"] for r in kernels})!=1:
            raise ValueError(f"Expected a single-stream replay in {path}")

    positions=[i for i,k in enumerate(kernels) if k["name"].startswith("flash_fwd")]
    if len(positions)!=layers:
        raise ValueError(f"Expected {layers} SDPA launches, got {len(positions)} in {path}")
    tags={}
    copies=1 if mode=="cache" else 2
    for attention in positions:
        if mode=="torch":
            start=attention-(2*5+copies)
            plan=kernels[start:attention-copies]
            if sum(r["name"].startswith("CatArrayBatchedCopy") for r in plan)!=2:
                raise ValueError(f"Unexpected PyTorch rotary kernels in {path}")
        else:
            start=attention-copies-1
            if kernels[start]["name"]!="_exact_prefill_rope":
                raise ValueError(f"Expected one exact rotary launch at layer boundary in {path}")
        tags[attention]="sdpa"
        for i in range(start,attention-copies):
            tags[i]="rotation"
        for i in range(attention-copies,attention):
            if "copy_kernel_cuda" not in kernels[i]["signature"]:
                raise ValueError(f"Expected one fixed-cache copy before SDPA in {path}")
            tags[i]="cache_copy"
    times=defaultdict(list)
    for i,phase in tags.items():
        times[phase].append(kernels[i]["end"]-kernels[i]["start"])
    record=[dict(profile=path.stem,mode=mode,phase=p,n_kernel_calls=len(t),sum_kernel_ns=sum(t))
            for p,t in times.items()]
    raw=[dict(profile=path.stem,mode=mode,phase=phase,**dict(kernels[i])) for i,phase in sorted(tags.items())]
    attention_signature=[tuple(kernels[i][key] for key in ("signature","gridX","gridY","gridZ","blockX","blockY"))
                         for i in positions]
    return record,raw,attention_signature


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary",type=Path)
    cli.add_argument("raw",type=Path)
    cli.add_argument("--layers",type=int,required=True)
    cli.add_argument("database",nargs="+",help="Supply one or more MODE=PROFILE.sqlite paths for the same scenario")
    args=cli.parse_args()
    grouped=[]
    for item in args.database:
        mode,name=item.split("=",1)
        grouped.append(measure(Path(name),mode,args.layers))
    reference=grouped[0][2]
    if any(profile[2]!=reference for profile in grouped):
        raise ValueError("Matched RoPE runs use different SDPA kernels or launch geometry")
    for i,p in enumerate((args.summary,args.raw)):
        records=[r for group in grouped for r in group[i]]
        opener=gzip.open if p.suffix==".gz" else open
        with opener(p,"wt",newline="") as f:
            dest=csv.DictWriter(f,records[0].keys(),lineterminator="\n")
            dest.writeheader()
            dest.writerows(records)


if __name__=="__main__":
    main()
