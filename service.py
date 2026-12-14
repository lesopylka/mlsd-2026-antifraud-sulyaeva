import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from models import features, scorer
from orders import CFG, Event, History, MONTH, PAY


def parse(body):
    fields = json.loads(body)
    if not isinstance(fields, dict) or set(fields) != set(Event._fields):
        raise ValueError("check required fields")
    order = Event(**fields)
    for value in order[:6]:
        if type(value) is not int or value < 0:
            raise ValueError("expected nonnegative integer")
    if order.event > order.arrival or not 1 <= order.amount <= 10**10:
        raise ValueError("bad time or amount")
    if type(order.risk) not in (int, float) or not 0 <= order.risk <= 1:
        raise ValueError("bad device risk")
    if order.payment not in PAY:
        raise ValueError("unknown payment")
    return order


class Queue:
    def __init__(self, limit):
        self.limit = limit
        self.month = None
        self.used = 0

    def decide(self, when, wanted):
        month = when // MONTH
        if self.month != month:
            self.used = 0
            self.month = month
        if not wanted:
            return "pass"
        if self.used >= self.limit:
            return "overflow"
        self.used += 1
        return "review"


def lookup(order, delay_ms=0):
    timeout = CFG["timeout_ms"]
    if delay_ms:
        time.sleep(min(timeout, delay_ms) / 1000)
    if delay_ms >= timeout:
        raise TimeoutError
    return order.risk


class Service:
    def __init__(self, model, fast=True, limit=None):
        self.history = History()
        self.queue = Queue(CFG["limit"] if limit is None else limit)
        self.fast = fast
        self.install(model)

    def install(self, model):
        if model["schema"] != "bins-v1":
            raise ValueError("unknown feature schema")
        self.model = model
        self.predict = scorer(model, self.fast)

    def handle(self, body, delay_ms=0):
        model = self.model
        result = dict(version=model["version"], schema=model["schema"], data=model["data"])
        try:
            order = parse(body)
            count = self.history.observe(order)
            risk = lookup(order, delay_ms)
            p = self.predict(features(order._replace(risk=risk), count))
            action = self.queue.decide(order.arrival, p >= model["threshold"])
            result.update(id=order.id, count=count, probability=p, action=action)
            status = 200
        except (ValueError, TypeError) as error:
            status = 422
            result.update(error=str(error))
        except TimeoutError:
            status = 503
            result.update(error="risk timeout", action="defer")
        return status, json.dumps(result).encode()


class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/predict":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 < length <= 8192:
                return self.send_error(400)
        except ValueError:
            return self.send_error(400)
        status, body = self.server.app.handle(self.rfile.read(length))
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def server(model, port=0, fast=True):
    httpd = HTTPServer(("127.0.0.1", port), Handler)
    httpd.app = Service(model, fast)
    return httpd


if __name__ == "__main__":
    with server(json.loads(Path("model.json").read_text()), 8080) as api:
        api.serve_forever()
