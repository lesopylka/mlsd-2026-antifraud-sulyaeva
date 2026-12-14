import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmark import benchmark
from evaluation import ladder, compare, assess
from orders import CFG, digest, generate, read, select
from release import monitor, incident, admit, verify_stream


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def code_id():
    paths = sorted(Path(".").glob("*.py")) + [Path("settings.json")]
    return hashlib.sha256("".join(p.name + digest(p) for p in paths).encode()).hexdigest()


def experiment(folder, size):
    folder.mkdir(exist_ok=True)
    stream = generate(folder, size)
    audit, hashes = {}, {}
    results = dict(source=code_id(), splits=audit, sha256=hashes, size=size)
    limit = CFG["limit"] * size // CFG["orders"]

    def month():
        path, bias, expected = next(stream)
        hashes[path.name] = digest(path)
        results.update(bias=bias, expected=expected)
        return list(read(path))

    def fingerprint():
        return hashlib.sha256(json.dumps({k: v for k, v in hashes.items() if k != "month2.csv"}).encode()).hexdigest()

    def part(rows, name):
        return select(rows, name, audit)

    train, valid = month(), month()
    t = time.monotonic()
    models, validation, winner = ladder(part(train, "train"), part(valid, "calibration"),
                                        part(valid, "validation"), fingerprint())
    results.update(validation=validation, winner=winner, fit_seconds=time.monotonic()-t)
    current = models[winner]
    save(folder / "ladder.json", models)
    print("Selected on validation:", winner, flush=True)
    test = part(month(), "test")
    offline, decisions = {}, {}
    for kind, model in models.items():
        offline[kind], decisions[kind] = assess(test, model, limit, details=True)
    results["test"] = offline
    results["bootstrap"] = {k: compare(before, decisions[winner]) for k, before in decisions.items()
                            if k != winner}
    plain, checks = assess(test, current, limit, fast=False)
    assert checks == decisions[winner]
    results["parity"] = dict(plain_cost=plain["cost"], cached_cost=offline[winner]["cost"],
                             identical=len(checks))
    del test, decisions, checks
    replay = part(month(), "replay")
    results["replay"], live = assess(replay, current, limit)
    results["monitor"] = monitor(part(train, "train"), live)
    results["online"] = verify_stream(current, live, limit)
    journal = incident(replay, models["linear"], current)
    save(folder / "incident.json", journal)
    print("Restored:", journal["transitions"][-1]["active"]["version"], flush=True)
    updated, tuning, _ = ladder(part(train + valid, "refit"), part(replay, "recalibration"),
                                part(replay, "retune"), fingerprint(), "v2", (winner,))
    candidate = updated[winner]
    save(folder / "candidate.json", candidate)
    gate = part(month(), "gate")
    speed = benchmark(folder, current, candidate, gate)
    results["speed"] = speed
    baseline, before = assess(gate, current, limit)
    challenger, after = assess(gate, candidate, limit)
    gain = compare(before, after)
    accepted = admit(baseline, challenger, speed["refit"], limit, gain["ci95"][1])
    active = candidate if accepted else current
    results["update"] = dict(validation=tuning, control=baseline, candidate=challenger,
                             bootstrap=gain, accepted=accepted, active=active["version"])
    (folder / "model.json").write_text(json.dumps(active))
    for file in ("model.json", "ladder.json", "candidate.json", "timings.csv", "incident.json"):
        hashes[file] = digest(folder / file)
    save(folder / "results.json", results)
    from report import render
    render(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--incident", action="store_true")
    args = parser.parse_args()
    folder = Path("quick" if args.quick else ".")
    if args.incident:
        models = json.loads((folder / "ladder.json").read_text())
        rows = list(read(folder / "month3.csv"))
        print(json.dumps(incident(rows, models["linear"], models["joint"]), indent=2))
    else:
        experiment(folder, 40000 if args.quick else CFG["orders"])
