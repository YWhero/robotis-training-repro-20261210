"""Recompute the historical float32 normalization statistics on restored inputs."""
import json
import numpy as np
import pyarrow.parquet as pq
from audit_v21 import ROOT, HERO
from verify_reproduction import FILTERED


def compare(key, dataset):
    saved = json.loads((ROOT / "historical_metadata" / key /
                        "experiment_cfg/dataset_statistics.json").read_text())["new_embodiment"]
    parts = {"observation.state": [], "action": []}
    for path in sorted((dataset / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=list(parts))
        for field in parts:
            parts[field].extend(np.asarray(row, dtype=np.float32)
                                for row in table[field].to_pylist())
    differences = []
    frames = len(parts["action"])
    for field, rows in parts.items():
        # Compute over the full contiguous 22-D array before slicing. This also
        # reproduces the original float32 accumulation order for mean/std.
        data = np.vstack(rows)
        stats = {"min": data.min(0), "max": data.max(0), "mean": data.mean(0),
                 "std": data.std(0), "q01": np.quantile(data, .01, axis=0),
                 "q99": np.quantile(data, .99, axis=0)}
        modality = "state" if field == "observation.state" else "action"
        for group, group_stats in saved[modality].items():
            span = slice(0, 8) if group == "arm_left" else slice(8, 16)
            if group not in ("arm_left", "arm_right"):
                raise ValueError(f"Unexpected group: {group}")
            for name, values in group_stats.items():
                error = float(np.max(np.abs(stats[name][span] - np.asarray(values))))
                if error > 1e-7:
                    differences.append({"group": f"{modality}.{group}", "stat": name,
                                        "max_abs_error": error})
    return {"frames": frames, "statistics_difference_over_1e_7": differences,
            "all_matching": not differences}


if __name__ == "__main__":
    datasets = {"726_729": FILTERED, "730_732_733": HERO /
                "groot_workspace/datasets/Task_000730_000732_000733_Place_PaperTowelRoll_On_Holder_lerobot"}
    report = {key: compare(key, path) for key, path in datasets.items()}
    (ROOT / "historical_statistics_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not all(row["all_matching"] for row in report.values()):
        raise SystemExit("Historical normalization statistics differ")
