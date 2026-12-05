"""Report paired timing changes and memory by execution path."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    runs = defaultdict(dict)
    for path in args.results:
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                key = int(row["tokens"]), int(row["layer"]), row["split"], int(row["seed"]), path
                runs[key][row["method"]] = row

    print("tokens, method, pairs, total_us, relative_to_mixed_pct, faster, "
          "relative_to_matched_panel_pct, metadata_bytes, peak_bytes, visits_per_batch, same_rank_visits")
    for tokens in sorted({key[0] for key in runs}):
        cases = [case for key, case in runs.items() if key[0] == tokens]
        for method in sorted({method for case in cases for method in case}):
            selected = [case for case in cases if method in case]
            deltas = [float(case[method]["total_us"]) / float(case["mixed"]["total_us"]) - 1
                      for case in selected]
            panel = [float(case[method]["total_us"]) / float(case["mixed-panel"]["total_us"]) - 1
                     for case in selected if method.endswith("-panel") and "mixed-panel" in case]
            panel_change = f"{100 * median(panel):+.2f}" if panel else ""
            rows = [case[method] for case in selected]
            metadata = [int(row["metadata_bytes"]) for row in rows if row["metadata_bytes"]]
            metadata_bytes = int(median(metadata)) if metadata else ""
            visits = [int(row["issued_expert_visits"]) for row in rows if row.get("issued_expert_visits")]
            rank_visits = [int(row["same_rank_expert_visits"]) for row in rows if row.get("same_rank_expert_visits")]
            visits_text = f"{sum(visits) / len(visits):.2f}" if visits else ""
            rank_text = f"{sum(rank_visits) / len(rank_visits):.2f}" if rank_visits else ""
            print(f"{tokens}, {method}, {len(rows)}, "
                  f"{median(float(row['total_us']) for row in rows):.2f}, "
                  f"{100 * median(deltas):+.2f}, {sum(delta < 0 for delta in deltas)}, {panel_change}, "
                  f"{metadata_bytes}, "
                  f"{int(median(int(row['peak_bytes']) for row in rows))}, {visits_text}, {rank_text}")


if __name__ == "__main__":
    main()
