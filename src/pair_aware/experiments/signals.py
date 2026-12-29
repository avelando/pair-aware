import signal
from contextlib import contextmanager

CAUGHT = (signal.SIGINT, signal.SIGTERM)


class Interrupted(BaseException):
    def __init__(self, number: int):
        super().__init__(number)
        self.number = number


class SignalGuard:
    def __init__(self) -> None:
        self.deferring = False
        self.pending: int | None = None

    def handle(self, number: int, frame: object) -> None:
        if not self.deferring:
            raise Interrupted(number)
        self.pending = number

    @contextmanager
    def installed(self):
        previous = {number: signal.signal(number, self.handle) for number in CAUGHT}
        try:
            yield self
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)

    @contextmanager
    def deferred(self):
        self.deferring = True
        try:
            yield
        finally:
            self.deferring = False
        if self.pending is not None:
            number, self.pending = self.pending, None
            raise Interrupted(number)
