import math
from collections import defaultdict
from functools import lru_cache

from orders import sigmoid, CFG


def features(order, count):
    return (min(4, int(math.log2(1 + order.amount / 1000))),
            int(order.age < 14), order.payment, min(count, 4), int(order.risk * 10))


def design(key, kind):
    amount, new, payment, count, risk = key
    x = (1, amount - 2, new, payment == "wallet", payment == "cash", count, risk / 5)
    if kind == "linear":
        return x
    return x + tuple(int(count >= c and risk >= r) for c in (1, 2, 3) for r in (5, 7, 8))


def dot(weights, x):
    return sum(a * b for a, b in zip(weights, x))


def fit_logit(groups, penalty=1.0):
    # Newton step for one coefficient at a time, keeping current logits.
    keys = list(groups)
    totals = [groups[k][0] for k in keys]
    positives = [groups[k][1] for k in keys]
    cols = list(zip(*keys))
    weights = [0.] * len(cols)
    logits = [0.] * len(keys)
    for _ in range(65):
        largest = 0
        for j, col in enumerate(cols):
            ridge = penalty if j else 0
            grad, curvature = -ridge * weights[j], ridge
            for i, value in enumerate(col):
                if value:
                    p = sigmoid(logits[i])
                    grad += value * (positives[i] - totals[i] * p)
                    curvature += totals[i] * p * (1 - p) * value ** 2
            step = max(-1, min(1, grad / max(curvature, 1e-10)))
            weights[j] += step
            largest = max(largest, abs(step))
            for i, value in enumerate(col):
                logits[i] += step * value
        if largest < 1e-6:
            break
    return weights


def aggregate(rows, transform):
    groups = defaultdict(lambda: [0, 0])
    for row in rows:
        counts = groups[transform(features(row.order, row.count))]
        counts[0] += 1
        counts[1] += row.y
    return groups


def raw(model, key):
    if model["kind"] == "constant":
        return model["weights"][0]
    return dot(model["weights"], design(key, model["kind"]))


def probability(model, key):
    intercept, slope = model["calibration"]
    return sigmoid(intercept + slope * (raw(model, key) + 5))


def scorer(model, fast):
    def predict(key):
        return probability(model, key)
    return lru_cache(maxsize=2048)(predict) if fast else predict


def fit(train, calibration, kind, version, data_hash):
    rate = sum(r.y for r in train) / len(train)
    model = dict(kind=kind, version=version, data=data_hash, schema="bins-v1",
                 weights=[math.log(rate / (1 - rate))], calibration=[-5, 1])
    if kind != "constant":
        groups = aggregate(train, lambda k: design(k, kind))
        model["weights"] = fit_logit(groups)
        cal = aggregate(calibration, lambda k: (1, raw(model, k) + 5))
        model["calibration"] = fit_logit(cal, .05)
    return model


def threshold(rows, probabilities):
    buckets = defaultdict(lambda: [0, 0])
    for row, p in zip(rows, probabilities):
        buckets[p][row.y] += 1
    cap = len(rows) * CFG["limit"] // CFG["orders"]
    best = (0, 1.01)
    saved = reviews = 0
    for p in sorted(buckets, reverse=True):
        fp, tp = buckets[p]
        reviews += fp + tp
        if reviews > cap:
            break
        saved += CFG["miss"] * tp - CFG["false_alarm"] * fp
        if saved > best[0]:
            best = saved, p
    return best[1]
