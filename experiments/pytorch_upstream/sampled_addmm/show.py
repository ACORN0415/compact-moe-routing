import csv, sys
for path in sys.argv[1:]:
    print(path)
    for r in csv.DictReader(open(path)):
        print(f"{r['m']:>5} k={r['k']:>3} d={r['degree']:>3} {r['dtype']:<16} {float(r['ms']):7.3f} ms  /fp16 {float(r['ratio_to_fp16']):5.2f}  /old {float(r['ratio_to_old']):5.2f}  peak {float(r['peak_extra_mib']):6.2f} MiB")
