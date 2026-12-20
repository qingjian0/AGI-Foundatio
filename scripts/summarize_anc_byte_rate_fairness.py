"""Fixed selection: minimum mean step-48 development BPB, then lower rate on ties."""
import json
import sys
from pathlib import Path
from statistics import mean

SEEDS = (211, 307, 401)
FAMILIES = ("anc_omega", "transformer")
RATES = (3e-5, 1e-4)


def main(folder):
    rows = [json.loads(p.read_text()) for p in folder.rglob("anc-rate-fairness.json")]
    assert sorted(row["seed"] for row in rows) == list(SEEDS)
    rows.sort(key=lambda row: row["seed"])
    arms = [{(a["arm"], a["lr"]): a for a in row["arms"]} for row in rows]
    keys = {(family, rate) for family in FAMILIES for rate in RATES}
    assert all(set(a) == keys for a in arms)
    for row in rows:
        assert row["target_bytes_per_arm"] == 1536
        assert row["panel_sha256"] == rows[0]["panel_sha256"]
        assert row["train_chapter_sha256"] == rows[0]["train_chapter_sha256"]
        for arm in row["arms"]:
            assert len(arm["trajectory"]) == 48
    grid = {f: {r: mean(a[f, r]["trajectory"][-1]["bpb"]["dev"] for a in arms)
                for r in RATES} for f in FAMILIES}
    chosen = {f: min(RATES, key=lambda r: (grid[f][r], r)) for f in FAMILIES}
    report = {"dev_grid": grid, "selected_rates": chosen, "seeds": SEEDS, "selected": {}}
    for family in FAMILIES:
        chosen_arms = [a[family, chosen[family]] for a in arms]
        endpoints = [a["trajectory"][-1]["bpb"] for a in chosen_arms]
        report["selected"][family] = {
            "per_seed_bpb": endpoints,
            "mean_bpb": {k: mean(p[k] for p in endpoints) for k in endpoints[0]},
            "mean_seconds_per_logged_cpu_step": mean(
                t["forward_to_update_seconds"] for a in chosen_arms for t in a["trajectory"]
            ),
        }
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
