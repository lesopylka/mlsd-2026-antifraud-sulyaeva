import hashlib
import json
import time

from benchmark import p95
from orders import CFG, DAY
from evaluation import metrics
from service import Service


def canary(user):
    return int(hashlib.sha256(str(user).encode()).hexdigest()[:8], 16) % 10 == 0


def bundle(model):
    return {k: model[k] for k in ("data", "schema", "version", "threshold")}


class Guard:
    def __init__(self, app, previous):
        self.app = app
        self.previous = previous
        self.bad = 0
        self.windows = []
        self.pending = []
        self.rolled = False

    def close_minute(self, observations, minute):
        self.pending.extend(observations)
        if len(self.pending) < CFG["window"]:
            return
        n = len(self.pending)
        errors = sum(status >= 400 for status, ms in self.pending)
        latency = p95([ms for status, ms in self.pending])
        breach = errors / n > CFG["error_rate"] or latency > CFG["p95_ms"]
        self.bad = self.bad + 1 if breach else 0
        self.windows.append(dict(end_minute=minute, n=n, errors=errors,
                                 rate=errors/n, p95=latency, bad=self.bad))
        self.pending.clear()
        if self.bad >= 2:
            self.app.install(self.previous)
            self.rolled = True


def incident(rows, previous, candidate):
    old, new = Service(previous), Service(candidate)
    log = [dict(stage="shadow", active=bundle(previous), shadow=bundle(candidate))]
    guard = Guard(new, previous)
    minute = rows[0].order.arrival // 60
    batch = []
    differences = shadow_errors = recovered = routed = 0
    shadow_times = []
    for i, row in enumerate(rows):
        e = row.order
        body = json.dumps(e._asdict())
        if i < 1000:
            control = old.handle(body)
            t = time.perf_counter_ns()
            status, answer = new.handle(body)
            shadow_times.append((time.perf_counter_ns() - t)/1e6)
            shadow_errors += status != 200
            differences += json.loads(control[1])["action"] != json.loads(answer).get("action")
            continue
        if i == 1000:
            if shadow_errors or p95(shadow_times) > CFG["p95_ms"]:
                raise RuntimeError("shadow failed")
            new.queue = old.queue
            new.history = old.history
            log.append(dict(stage="canary", n_shadow=i, different=differences,
                            errors=shadow_errors, p95=p95(shadow_times), share=.1,
                            active=bundle(candidate)))
            minute = e.arrival // 60
        if not guard.rolled and e.arrival // 60 != minute:
            guard.close_minute(batch, minute)
            batch = []
            minute = e.arrival // 60
            if guard.rolled:
                log.append(dict(stage="rollback", at=e.arrival, routed=routed, missing_risk=routed // 25,
                                active=bundle(new.model)))
        if guard.rolled:
            status, answer = new.handle(body)
            assert status == 200 and json.loads(answer)["version"] == previous["version"]
            recovered += 1
            if recovered == 1000:
                log.append(dict(stage="stable", n=recovered, errors=0, active=bundle(new.model)))
                break
        elif canary(e.user):
            routed += 1
            if routed % 25 == 0:
                invalid = e._asdict()
                del invalid["risk"]
                body = json.dumps(invalid)
            t = time.perf_counter_ns()
            status, answer = new.handle(body)
            batch.append((status, (time.perf_counter_ns() - t) / 1e6))
        else:
            old.handle(body)
    assert recovered == 1000 and new.model == previous
    return dict(transitions=log, windows=guard.windows)


def monitor(reference, replay):
    base = sum(r.order.age < 14 for r in reference) / len(reference)
    app_input = [r.order._replace(age=1) if i % 3 == 0 else r.order
                 for i, (r, _, _) in enumerate(replay[:1000])]
    share = sum(e.age < 14 for e in app_input) / len(app_input)
    delayed = []
    for day in (120, 127):
        ready = [d for d in replay if d[0].ready <= day * DAY]
        delayed.append(dict(day=day, coverage=len(ready)/len(replay), quality=metrics(ready)))
    return dict(drift=dict(n=len(app_input), reference=base, new_share=share,
                           action="audit input and pause rollout" if share - base > .1 else "continue"),
                delayed=delayed)


def admit(current, candidate, speed, limit, upper):
    return (upper < 0 and candidate["cost"] < current["cost"] and candidate["requested"] <= limit
            and speed["http"]["p95"] <= CFG["p95_ms"]
            and speed["burst"]["p95"] <= CFG["p95_ms"])


def verify_stream(model, replay, limit):
    app = Service(model, limit=limit)
    errors = overflow = 0
    for row, expected, review in replay:
        status, body = app.handle(json.dumps(row.order._asdict()))
        answer = json.loads(body)
        errors += status != 200
        assert answer["probability"] == expected and answer["count"] == row.count
        assert (answer["action"] == "review") == review
        overflow += answer["action"] == "overflow"
    return dict(n=len(replay), errors=errors, reviews=app.queue.used, overflow=overflow)
