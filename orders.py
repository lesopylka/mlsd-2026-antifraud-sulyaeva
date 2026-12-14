import csv
import hashlib
import json
import math
import random
from collections import defaultdict, deque, namedtuple
from pathlib import Path

CFG = json.loads(Path("settings.json").read_text())
DAY = 86400
MONTH = 30 * DAY
PAY = ("card", "wallet", "cash")
Event = namedtuple("Event", "id user event arrival amount age payment risk")
Row = namedtuple("Row", "order count ready y")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-40, min(40, x))))


class History:
    def __init__(self):
        self.by_user = defaultdict(deque)
        self.pending = deque()
        self.last = -1

    def observe(self, event):
        now = event.arrival
        if not event.event <= now or now < self.last:
            raise ValueError("invalid clock")
        self.last = now
        while self.pending and self.pending[0].arrival <= now - 3600:
            old = self.pending.popleft()
            queue = self.by_user[old.user]
            queue.popleft()
            if not queue:
                del self.by_user[old.user]
        visits = self.by_user[event.user]
        count = sum(now - 3600 < t <= now for t in visits)
        visits.append(event.event)
        self.pending.append(event)
        return count


def stream(rng, month, size):
    events = []
    start = month * MONTH
    while len(events) < size:
        user = month * size + len(events)
        t = start + rng.randrange(MONTH - 3600)
        age = int(rng.expovariate(1 / 140))
        risk = round(rng.betavariate(1.3, 2.4), 5)
        burst = rng.random() < 0.06
        length = rng.randint(3, 7) if burst else 1
        for _ in range(min(length, size - len(events))):
            t += rng.randint(1, 200)
            delay = rng.randint(60, 1800) if rng.random() < .04 else rng.randrange(4)
            amount = max(1, round(rng.lognormvariate(8, 1)))
            payment = rng.choices(PAY, (6, 3, 1))[0]
            events.append(Event(month * size + len(events), user, t, t + delay,
                                amount, age, payment, risk))
    return sorted(events, key=lambda e: (e.arrival, e.id))


def signal(e, count):
    return (0.55 * math.log(e.amount / 3000) + 1.5 * (e.age < 14)
            + .8 * (e.payment == "wallet") + 2 * e.risk
            + 5.7 * (count >= 2 and e.risk >= .72))


def eligible(row, period):
    start, stop, asof = CFG["periods"][period]
    return start * DAY <= row.order.arrival < stop * DAY and row.ready <= asof * DAY


def generate(folder, size):
    rng = random.Random(CFG["seed"])
    labels = random.Random(CFG["seed"] + 1)
    history = History()
    for month in range(5):
        events = stream(rng, month, size)
        rows = [Row(e, history.observe(e), e.event + CFG["label_days"] * DAY, None)
                for e in events]
        scores = [signal(r.order, r.count) + rng.gauss(0, .45) for r in rows]
        if month == 0:
            train = [s for s, r in zip(scores, rows) if eligible(r, "train")]
            lo, hi = -25, 0
            for _ in range(38):
                bias = (lo + hi) / 2
                rate = sum(1 / (1 + math.exp(-s - bias)) for s in train) / len(train)
                if rate < CFG["target"]:
                    lo = bias
                else:
                    hi = bias
        path = folder / f"month{month}.csv"
        with path.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow((*Event._fields, "count", "ready", "y"))
            for r, s in zip(rows, scores):
                writer.writerow((*r.order, r.count, r.ready, int(labels.random() < sigmoid(s + bias))))
        yield path, bias, rate


def read(path):
    with path.open() as f:
        rows = csv.reader(f)
        next(rows)
        for fields in rows:
            e = Event(*map(int, fields[:6]), fields[6], float(fields[7]))
            yield Row(e, *map(int, fields[8:]))


def select(rows, name, audit):
    a, b, cutoff = CFG["periods"][name]
    subset = [r for r in rows if a * DAY <= r.order.arrival < b * DAY]
    result = [r for r in subset if eligible(r, name)]
    audit[name] = dict(start=a, end=b, asof=cutoff, n=len(result),
                       immature=len(subset) - len(result), positives=sum(r.y for r in result))
    return result
