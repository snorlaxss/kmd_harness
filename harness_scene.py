"""Latest completed perception frame for the perception process."""
import threading
import time


class LatestScene:
    def __init__(self, capture, stopped, max_age):
        self.capture = capture
        self.stopped = stopped
        self.max_age = max_age
        self.condition = threading.Condition()
        self.closed = threading.Event()
        self.latest = None
        self.thread = threading.Thread(target=self._produce, name="harness-perception", daemon=True)

    def _produce(self):
        while not self.closed.is_set() and not self.stopped():
            started = time.monotonic()
            try:
                scene = self.capture()
            except Exception as exc:
                scene = {"ok": False, "error": str(exc)}
            with self.condition:
                self.latest = started, scene
                self.condition.notify_all()
            if not scene["ok"]:
                self.closed.wait(0.25)

    def read(self, after=0, cancelled=None):
        deadline = time.monotonic() + max(10, self.max_age * 2)
        with self.condition:
            while not self.stopped() and not self.closed.is_set() and not (cancelled and cancelled()):
                now = time.monotonic()
                if self.latest:
                    started, scene = self.latest
                    if started > after and now - started <= self.max_age:
                        return scene
                if now >= deadline:
                    return {"ok": False, "error": "No fresh perception frame"}
                self.condition.wait(min(0.15, deadline - now))
        return {"ok": False, "error": "Perception stopped"}

    def close(self):
        self.closed.set()
        self.thread.join()
