"""Per-image hard-label oracle with strict forward-evaluation accounting."""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import Future
from queue import Empty, Queue
from threading import Lock, Thread
from time import monotonic
from typing import Any, Callable


class QueryBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class QueryCounts:
    oracle_calls: int
    base_model_evaluations: int
    initialization_evaluations: int


class CountingOracle:
    """Wrap a label function and charge every underlying forward evaluation.

    `evaluations_per_call` is the fixed number of base-model forwards performed by
    one exposed prediction. For randomized smoothing, set it to the fixed Monte
    Carlo sample count used by that target's frozen prediction rule.
    """

    def __init__(
        self,
        predict: Callable[[Any], int],
        *,
        budget: int,
        evaluations_per_call: int = 1,
        initialization_evaluations: int = 0,
    ) -> None:
        if budget <= 0:
            raise ValueError("budget must be positive")
        if evaluations_per_call <= 0:
            raise ValueError("evaluations_per_call must be positive")
        if initialization_evaluations < 0:
            raise ValueError("initialization_evaluations cannot be negative")
        if initialization_evaluations > budget:
            raise QueryBudgetExceeded("shared initialization already exceeds budget")
        self._predict = predict
        self.budget = budget
        self.evaluations_per_call = evaluations_per_call
        self._initialization = initialization_evaluations
        self._calls = 0
        self._attack_evaluations = 0
        self._lock = Lock()

    def __call__(self, image: Any) -> int:
        with self._lock:
            next_total = self._initialization + self._attack_evaluations + self.evaluations_per_call
            if next_total > self.budget:
                raise QueryBudgetExceeded(
                    f"query budget {self.budget} would be exceeded by call {self._calls + 1}"
                )
            # Reserve before inference so concurrent workers cannot overspend.
            self._calls += 1
            self._attack_evaluations += self.evaluations_per_call
        # A failed inference attempt is still charged: the target may already have
        # evaluated the input before raising (for example, a CUDA timeout).
        return int(self._predict(image))

    @property
    def counts(self) -> QueryCounts:
        with self._lock:
            return QueryCounts(
                oracle_calls=self._calls,
                base_model_evaluations=self._initialization + self._attack_evaluations,
                initialization_evaluations=self._initialization,
            )


class DynamicBatchPredictor:
    """Batch simultaneous image-level requests through one model forward path.

    A worker thread can submit a blocking single-image label request while this
    service collects up to `max_batch_size` requests for `max_wait_ms`. Query
    accounting remains per image in each worker's CountingOracle.
    """

    def __init__(self, predict_batch: Callable[[list[Any]], list[int]], *,
                 max_batch_size: int = 64, max_wait_ms: float = 2.0) -> None:
        if max_batch_size <= 0 or max_wait_ms < 0:
            raise ValueError("invalid dynamic batching settings")
        self._predict_batch = predict_batch
        self._max_batch_size = max_batch_size
        self._max_wait = max_wait_ms / 1000.0
        self._queue: Queue = Queue()
        self._lock = Lock()
        self._closed = False
        self._thread = Thread(target=self._serve, name="tsba-query-batcher", daemon=True)
        self._thread.start()

    def __call__(self, image: Any) -> int:
        future: Future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("dynamic batch predictor is closed")
            self._queue.put((image, future))
        return int(future.result())

    def _serve(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                return
            requests = [first]
            deadline = monotonic() + self._max_wait
            stop_after_batch = False
            while len(requests) < self._max_batch_size:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                try:
                    item = self._queue.get(timeout=remaining)
                except Empty:
                    break
                if item is None:
                    stop_after_batch = True
                    break
                requests.append(item)
            try:
                labels = self._predict_batch([item[0] for item in requests])
                labels = list(labels)
                if len(labels) != len(requests):
                    raise ValueError("batch predictor returned a different number of labels")
                for (_, future), label in zip(requests, labels):
                    future.set_result(int(label))
            except Exception as exc:
                for _, future in requests:
                    future.set_exception(exc)
            if stop_after_batch:
                return

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        self._thread.join()

    def __enter__(self) -> "DynamicBatchPredictor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
