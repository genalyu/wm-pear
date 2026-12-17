"""Paired, complete-episode comparison. Fail closed on missing cases, duplicates or mixed policy files."""

import argparse
import json
from pathlib import Path

from .stream_run import cases


def key(case):
    if case["suite"] == "robodojo":
        return case["suite"], case["task"], case["layout_set"], case["layout_id"], case["random_seed"], case["config_name"]
    return case["suite"], case["task"], case["trial"]


def read(root, expected, *, pure):
    outcomes, versions = {}, set()

    def add(k, result):
        if k in outcomes or k not in expected or type(result["success"]) is not bool or result["steps"] < 0:
            raise ValueError(f"Invalid or duplicate case: {k}")
        outcomes[k] = result["success"]

    if pure:
        for path in root.rglob("run-libero_*.txt"):
            result = json.loads(path.read_text())
            add(key(result), result)
    for path in root.rglob("results.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["case"]["split"] != "test" or len(row["results"]) != 1:
                raise ValueError("Expected one held-out episode per case")
            versions.add(row["version"])
            add(key(row["case"]), row["results"][0])
    if len(versions) != 1 or ("pure-pear" in versions) != pure:
        raise ValueError("Expected one frozen policy")
    if outcomes.keys() != expected:
        raise ValueError(f"Missing {len(expected - outcomes.keys())} cases")
    return outcomes, versions.pop()


def compare(pure, candidate):
    if pure.keys() != candidate.keys() or not pure:
        raise ValueError("Unpaired comparison")
    report = {}
    for scope in ("libero", "robodojo", *sorted({k[0] for k in pure if k[0] != "robodojo"})):
        rows = [(pure[k], candidate[k]) for k in pure if (k[0].startswith("libero_") if scope == "libero" else k[0] == scope)]
        if not rows:
            raise ValueError("Missing benchmark")
        n = len(rows)
        gain = sum(b and not a for a, b in rows)
        loss = sum(a and not b for a, b in rows)
        report[scope] = dict(n=n, pure=sum(a for a, b in rows), unified=sum(b for a, b in rows),
                             gains=gain, regressions=loss, percentage_points=100. * (gain - loss) / n)
    return report


def main():
    p = argparse.ArgumentParser()
    for name in ("layouts", "pure", "candidate"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    expected = {key(case) for case in cases("test", json.loads(args.layouts.read_text()), 1217)}
    a, _ = read(args.pure, expected, pure=True)
    b, version = read(args.candidate, expected, pure=False)
    report = compare(a, b)
    ahead = all(report[k]["gains"] > report[k]["regressions"] for k in ("libero", "robodojo"))
    print(json.dumps(dict(candidate=version, benchmarks=report, ahead_on_both=ahead), indent=2))


if __name__ == "__main__":
    main()
