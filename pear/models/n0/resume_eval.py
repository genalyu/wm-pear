"""Resume only immutable evaluation outcomes. Reject ambiguous records, including duplicates."""

import json


def case_id(case):
    return json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False)


def previous(paths, roster, version, seeds):
    """Return completed indices from read-only shard logs, independent of the new partition."""
    if len(seeds) != len(roster):
        raise ValueError("Missing evaluation seeds")
    lookup = {case_id(c): i for i, c in enumerate(roster)}
    if len(lookup) != len(roster) or any(c["split"] not in ("validation", "test") for c in roster):
        raise ValueError("Invalid evaluation roster")
    done = {}
    pure = version == "pure-pear"
    for path in paths:
        with path.open(encoding="utf-8") as log:
            for line in log:
                item = json.loads(line)
                index = lookup.get(case_id(item["case"]))
                if index is None or index in done or item["version"] != version or len(item["results"]) != 1:
                    raise ValueError(f"Unexpected case, duplicate, or changed policy in {path}")
                result = item["results"][0]
                if ((not pure and result.get("temperature", 0.) != 0.)
                        or result["seed" if pure else "sample_seed"] != seeds[index]
                        or type(result["success"]) is not bool or type(result["steps"]) is not int
                        or result["steps"] < int(not pure) or item["elapsed"] <= 0):
                    raise ValueError(f"Invalid evaluation result in {path}")
                if pure and (result["reason"] not in {"success", "terminal", "invalid", "context_limit", "token_budget"}
                             or (result["reason"] == "success") != result["success"]):
                    raise ValueError(f"Invalid terminal outcome in {path}")
                done[index] = item
    return done
