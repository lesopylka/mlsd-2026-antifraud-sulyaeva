import random
from collections import Counter

from models import features, raw, scorer, threshold, fit
from orders import CFG, DAY, sigmoid

SLICES = {
    "new <14d": lambda e: e.age < 14,
    "established": lambda e: e.age >= 14,
    "amount >=10000": lambda e: e.amount >= 10000,
    "wallet": lambda e: e.payment == "wallet"
}


def loss(y, review):
    if y:
        return 0 if review else CFG["miss"]
    return CFG["false_alarm"] if review else 0


def metrics(data):
    n = len(data)
    if not n:
        return {"n": 0}
    positives = sum(r.y for r, p, flag in data)
    tp = sum(r.y for r, p, flag in data if flag)
    checks = sum(flag for r, p, flag in data)
    fn, fp = positives - tp, checks - tp
    return dict(n=n, positives=positives, reviews=checks, tp=tp, fp=fp, fn=fn,
                cost=fn * CFG["miss"] + fp * CFG["false_alarm"],
                recall=tp / positives if positives else None,
                precision=tp / checks if checks else None,
                brier=sum((r.y - p)**2 for r, p, flag in data) / n)


def reliability(data):
    bins = []
    left = 0
    for right in (.001, .005, .01, .02, .05, .1, .2, .5, 1.01):
        part = [(r.y, p) for r, p, _ in data if left <= p < right]
        if part:
            n = len(part)
            bins.append(dict(lower=left, n=n, actual=sum(y for y, p in part) / n,
                             predicted=sum(p for y, p in part) / n))
        left = right
    return bins


def assess(rows, model, limit, fast=True, details=False):
    predict = scorer(model, fast)
    data = []
    requested = 0
    for r in rows:
        p = predict(features(r.order, r.count))
        want = p >= model["threshold"]
        requested += want
        data.append((r, p, want and requested <= limit))
    result = metrics(data)
    result["requested"] = requested
    if details:
        result["slices"] = {name: metrics([d for d in data if keep(d[0].order)])
                            for name, keep in SLICES.items()}
        result["bins"] = reliability(data)
        result["uncalibrated_brier"] = sum(
            (sigmoid(raw(model, features(r.order, r.count))) - r.y)**2 for r in rows
        ) / len(rows)
    return result, data


def compare(before, after):
    daily = Counter()
    for (r, _, a), (other, _, b) in zip(before, after, strict=True):
        assert r.order.id == other.order.id
        daily[r.order.arrival // DAY] += loss(r.y, b) - loss(r.y, a)
    rng = random.Random(CFG["seed"])
    blocks = list(daily.values())
    samples = sorted(sum(rng.choices(blocks, k=len(blocks))) for _ in range(CFG["bootstrap"]))
    return dict(delta=sum(blocks), ci95=[samples[len(samples)//40], samples[-len(samples)//40-1]],
                daily=blocks)


def ladder(train, cal, valid, data_hash, generation="v1", kinds=("constant", "linear", "joint")):
    models, results = {}, {}
    for kind in kinds:
        model = fit(train, cal, kind, generation + "-" + kind, data_hash)
        predict = scorer(model, True)
        probabilities = [predict(features(r.order, r.count)) for r in valid]
        model["threshold"] = threshold(valid, probabilities)
        models[kind] = model
        results[kind] = assess(valid, model, CFG["limit"])[0]
        results[kind]["threshold"] = model["threshold"]
    return models, results, min(results, key=lambda k: results[k]["cost"])
