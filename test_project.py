import json
import random
import unittest
from pathlib import Path

from evaluation import assess, compare
from models import features, probability, threshold
from orders import DAY, MONTH, Event, Row, History, eligible, stream, signal
from release import Guard, admit, canary
from service import Service, Queue

SAMPLE = json.loads(Path("sample.json").read_text())
MODEL = dict(schema="bins-v1", version="a", data="one", kind="linear",
             weights=[-3, 0, 0, 0, 0, 2, 1], calibration=[-5, 1], threshold=.2)


class DataTests(unittest.TestCase):
    def test_arrival(self):
        order = Event(**SAMPLE)
        earlier = order._replace(id=2, event=50, arrival=120)
        later = order._replace(id=3, event=125, arrival=125)
        def run(events):
            service = Service(MODEL)
            return [json.loads(service.handle(json.dumps(e._asdict()))[1]) for e in events]
        normal = run([order, later])
        delayed = run([order, earlier, later])
        self.assertEqual(delayed[0], normal[0])
        self.assertEqual(delayed[2]["count"], 2)
        self.assertNotEqual(delayed[2]["probability"], normal[1]["probability"])

    def test_bounds(self):
        history = History()
        event = Event(**SAMPLE)
        history.observe(event)
        self.assertEqual(history.observe(event._replace(event=3700, arrival=3700)), 0)
        with self.assertRaises(ValueError):
            history.observe(event)
        with self.assertRaises(ValueError):
            history.observe(event._replace(event=5000, arrival=4000))

    def test_labels(self):
        row = Row(Event(**SAMPLE), 0, 30 * DAY, 1)
        self.assertTrue(eligible(row, "train"))
        self.assertFalse(eligible(row._replace(ready=row.ready + 1), "train"))
        self.assertFalse(eligible(row._replace(order=row.order._replace(arrival=30*DAY)), "train"))

    def test_generator(self):
        e = Event(**SAMPLE)
        self.assertGreater(signal(e, 3), signal(e, 1))
        self.assertEqual(stream(random.Random(2026), 0, 50), stream(random.Random(2026), 0, 50))

    def test_online_parity(self):
        app, history = Service(MODEL), History()
        for e in stream(random.Random(2026), 0, 300):
            count = history.observe(e)
            answer = json.loads(app.handle(json.dumps(e._asdict()))[1])
            self.assertEqual(answer["probability"], probability(MODEL, features(e, count)))


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.app = Service(MODEL)

    def test_category(self):
        self.assertEqual(self.app.handle(json.dumps(dict(SAMPLE, payment="btc")))[0], 422)

    def test_missing(self):
        self.assertEqual(self.app.handle("{}")[0], 422)

    def test_order(self):
        reverse = dict(reversed(list(SAMPLE.items())))
        self.assertEqual(self.app.handle(json.dumps(reverse)), Service(MODEL).handle(json.dumps(SAMPLE)))

    def test_timeout_and_recovery(self):
        self.assertEqual(self.app.handle(json.dumps(SAMPLE), 1000)[0], 503)
        self.assertEqual(self.app.handle(json.dumps(dict(SAMPLE, id=102)))[0], 200)

    def test_invalid_numbers(self):
        for value in (True, -1, 1.1, float("nan")):
            self.assertEqual(self.app.handle(json.dumps(dict(SAMPLE, risk=value)))[0], 422)

    def test_queue(self):
        q = Queue(1)
        self.assertEqual(q.decide(0, True), "review")
        self.assertEqual(q.decide(1, True), "overflow")
        self.assertEqual(q.decide(MONTH, True), "review")


class OperationsTests(unittest.TestCase):
    def test_rollback(self):
        old = dict(MODEL, version="previous", data="old", weights=[0]*7, threshold=.6)
        app = Service(MODEL)
        g = Guard(app, old)
        g.close_minute([(503, 2)]*500, 0)
        self.assertFalse(g.windows)
        g.close_minute([(200, 1)]*500, 1)
        self.assertFalse(g.rolled)
        g.close_minute([(200, 101)]*1000, 2)
        self.assertTrue(g.rolled)
        self.assertEqual(app.handle(json.dumps(SAMPLE)), Service(old).handle(json.dumps(SAMPLE)))
        with self.assertRaises(ValueError):
            app.install(dict(old, schema="bad"))

    def test_reset(self):
        g = Guard(Service(MODEL), MODEL)
        for i, status in enumerate([500, 200, 500]):
            g.close_minute([(status, 2)] * 1000, i)
        self.assertFalse(g.rolled)
        self.assertEqual([canary(i) for i in range(100)], [canary(i) for i in range(100)])

    def test_gate(self):
        current = dict(cost=100)
        speed = dict(http=dict(p95=1), burst=dict(p95=2))
        good = dict(cost=90, requested=20)
        self.assertTrue(admit(current, good, speed, 20, -1))
        self.assertFalse(admit(current, good, speed, 20, 1))
        self.assertFalse(admit(current, good, speed, 19, -1))
        self.assertFalse(admit(current, dict(good, cost=101), speed, 20, -1))
        self.assertFalse(admit(current, good, dict(speed, http=dict(p95=101)), 20, -1))

    def test_cost(self):
        row = Row(Event(**SAMPLE), 0, 0, 1)
        rows = [row] + [row._replace(y=0)] * 99
        self.assertEqual(threshold(rows, [.9]+[.1]*99), .9)
        result, first = assess(rows[::-1], dict(MODEL, threshold=0), 1)
        self.assertEqual(result["cost"], 8150)
        _, second = assess(rows[::-1], dict(MODEL, threshold=1.01), 1)
        self.assertEqual(compare(first, second)["delta"], -150)
