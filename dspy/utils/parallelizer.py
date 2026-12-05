import contextlib
import copy
import logging
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Collection, Generator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from enum import Enum
from types import FrameType
from typing import Any, TypeVar, cast

import tqdm

from dspy.dsp.utils.settings import settings, thread_local_overrides
from dspy.utils.callback_context import _bind_active_call_id

T = TypeVar("T")
R = TypeVar("R")
_WorkerResult = tuple[int, R | Exception | str | None]

logger = logging.getLogger(__name__)


class _ResultState(Enum):
    # A distinct sentinel type lets ty separate unfinished slots from task results.
    UNSET = "unset"


_UNSET = _ResultState.UNSET

# Returned by a worker that lost its attempt before entering the user function
# (its slot was abandoned in favor of a resubmitted attempt).
_STALE_ATTEMPT = "stale_attempt"


class _SlotState(Enum):
    # The authoritative attempt is running (or about to enter the user function).
    RUNNING = "running"
    # The running attempt timed out and was explicitly abandoned; a resubmitted
    # attempt with a new generation is now authoritative.
    RETRYING = "retrying"
    # The slot has its single definitive outcome; nothing may change it.
    FINALIZED = "finalized"


class _SlotStateHolder:
    """Forward-only state machine for one input index, guarded by a lock.

    A slot advances ``RUNNING -> RETRYING -> FINALIZED`` when a straggler is
    resubmitted, or ``RUNNING -> FINALIZED`` on the first attempt. Each
    submitted attempt carries a generation; only the attempt matching
    ``generation`` may claim the worker entry and settle the slot. Outcomes from
    abandoned (stale) attempts are discarded instead of racing for the slot.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = _SlotState.RUNNING
        self.generation = 0

    def claim(self, generation: int) -> bool:
        """Worker entry guard: whether this attempt is still authoritative."""
        with self.lock:
            return self.state is not _SlotState.FINALIZED and generation == self.generation

    def abandon(self) -> int | None:
        """Mark the current RUNNING attempt abandoned and advance generation.

        Returns the new authoritative generation for the resubmitted attempt, or
        ``None`` if the slot cannot be resubmitted (already retrying/finalized).
        """
        with self.lock:
            if self.state is not _SlotState.RUNNING:
                return None
            self.state = _SlotState.RETRYING
            self.generation += 1
            return self.generation

    def settle(self, generation: int) -> bool:
        """Finalize the slot with this attempt's outcome.

        Returns ``True`` when the caller's attempt is the authoritative one and
        the slot was finalized; ``False`` for stale/duplicate attempts.
        """
        with self.lock:
            if self.state is _SlotState.FINALIZED or generation != self.generation:
                return False
            self.state = _SlotState.FINALIZED
            return True


class ParallelExecutor:
    def __init__(
        self,
        num_threads: int | None = None,
        max_errors: int | None = None,
        disable_progress_bar: bool = False,
        provide_traceback: bool | None = None,
        compare_results: bool = False,
        timeout: float = 120,
        straggler_limit: int = 3,
    ) -> None:
        """
        Propagates DSPy settings and callback ancestry into each task while isolating task-local changes,
        irrespective of whether num_threads == 1 or > 1. Handles also straggler timeouts.
        """
        self.num_threads = num_threads or settings.num_threads
        self.max_errors = settings.max_errors if max_errors is None else max_errors
        self.disable_progress_bar = disable_progress_bar
        self.provide_traceback = provide_traceback if provide_traceback is not None else settings.provide_traceback
        self.compare_results = compare_results
        self.timeout = timeout
        self.straggler_limit = straggler_limit

        self.error_count = 0
        self.error_lock = threading.Lock()
        self.cancel_jobs = threading.Event()
        self.failed_indices: list[int] = []
        self.exceptions_map: dict[int, Exception] = {}

    def execute(self, function: Callable[[T], R], data: Collection[T]) -> list[R | None]:
        """Return results in input iteration order, with None for failed or unfinished items.

        Successful tasks may also return None. Use failed_indices and exceptions_map
        to identify task exceptions. With compare_results=True, each non-None result
        must support indexing its final element as a numeric score.
        """
        tqdm.tqdm._instances.clear()
        function = _bind_active_call_id(function)
        if self.num_threads == 1:
            return self._execute_sequential(function, data)
        return self._execute_parallel(function, data)

    def _wrap_function(self, user_function: Callable[[T], R]) -> Callable[[T], R | Exception | None]:
        def safe_func(item: T) -> R | Exception | None:
            if self.cancel_jobs.is_set():
                return None
            try:
                return user_function(item)
            except Exception as e:
                if self.provide_traceback:
                    logger.error(f"Error for {item}: {e}\n{traceback.format_exc()}")
                else:
                    logger.error(f"Error for {item}: {e}. Set `provide_traceback=True` for traceback.")
                return e

        return safe_func

    def _record_failure(self, idx: int, exception: Exception) -> None:
        """Record the single definitive failure of a finalized slot.

        Error accounting happens only when an authoritative attempt settles a
        slot, so exceptions from abandoned (stale) resubmission attempts never
        inflate the error count or trip ``max_errors``.
        """
        with self.error_lock:
            self.error_count += 1
            self.failed_indices.append(idx)
            self.exceptions_map[idx] = exception
            if self.error_count >= self.max_errors:
                self.cancel_jobs.set()

    def _execute_sequential(self, function: Callable[[T], R], data: Collection[T]) -> list[R | None]:
        """Execute items sequentially on the main thread."""
        safe_function = self._wrap_function(function)
        results: list[R | _ResultState | None] = [_UNSET] * len(data)

        pbar = tqdm.tqdm(
            total=len(data),
            dynamic_ncols=True,
            disable=self.disable_progress_bar,
            file=sys.stdout,
        )

        try:
            for idx, item in enumerate(data):
                if self.cancel_jobs.is_set():
                    break

                outcome = safe_function(item)
                self._process_outcome(results, idx, outcome)
                self._report_progress(pbar, results, len(data))
        except KeyboardInterrupt:
            self.cancel_jobs.set()
            logger.warning("SIGINT received. Cancelling.")
            raise
        finally:
            pbar.close()

        if self.cancel_jobs.is_set():
            logger.warning("Execution cancelled due to errors or interruption.")
            raise Exception("Execution cancelled due to errors or interruption.")

        return [None if result is _UNSET else result for result in results]

    def _execute_parallel(self, function: Callable[[T], R], data: Collection[T]) -> list[R | None]:
        safe_function = self._wrap_function(function)
        results: list[R | _ResultState | None] = [_UNSET] * len(data)
        job_cancelled = "cancelled"
        stale_attempt = _STALE_ATTEMPT

        # One forward-only state machine per input index. The slot decides, once,
        # which attempt is authoritative; late outcomes from abandoned attempts
        # are discarded instead of racing for the slot or double-counting.
        slots = [_SlotStateHolder() for _ in data]

        # We resubmit at most once per item.
        start_time_map: dict[int, float] = {}
        start_time_lock = threading.Lock()

        # This is the worker function each thread will run.
        def worker(
            parent_overrides: dict[str, Any],
            submission_id: int,
            index: int,
            item: T,
            slot: _SlotStateHolder,
            generation: int,
        ) -> _WorkerResult[R]:
            if self.cancel_jobs.is_set():
                return index, job_cancelled
            # Entry guard: a worker only enters the user function when its own
            # attempt is still the authoritative one for the slot.
            if not slot.claim(generation):
                return index, stale_attempt
            # Record actual start time
            with start_time_lock:
                start_time_map[submission_id] = time.time()

            # Apply parent's thread-local overrides
            original = thread_local_overrides.get()
            new_overrides = {**original, **parent_overrides.copy()}
            if new_overrides.get("usage_tracker"):
                # Usage tracker needs to be deep copied across threads so that each thread tracks its own usage
                new_overrides["usage_tracker"] = copy.deepcopy(new_overrides["usage_tracker"])
            token = thread_local_overrides.set(new_overrides)

            try:
                return index, safe_function(item)
            finally:
                thread_local_overrides.reset(token)

        # Handle Ctrl-C in the main thread
        @contextlib.contextmanager
        def interrupt_manager() -> Generator[None, None, None]:
            if threading.current_thread() is threading.main_thread():
                orig_handler = signal.getsignal(signal.SIGINT)

                def handler(sig: int, frame: FrameType | None) -> None:
                    self.cancel_jobs.set()
                    logger.warning("SIGINT received. Cancelling.")
                    if callable(orig_handler):
                        orig_handler(sig, frame)
                    else:
                        # SIG_DFL and SIG_IGN are enum sentinels, not functions.
                        # While evaluation owns SIGINT it means cancellation;
                        # restore the original disposition on leaving this scope.
                        signal.default_int_handler(sig, frame)

                signal.signal(signal.SIGINT, handler)
                try:
                    yield
                finally:
                    signal.signal(signal.SIGINT, orig_handler)
            else:
                yield

        executor = ThreadPoolExecutor(max_workers=self.num_threads)
        try:
            with interrupt_manager():
                parent_overrides = thread_local_overrides.get().copy()

                # future -> (submission_id, index, attempt generation, item)
                futures_map: dict[Future[_WorkerResult[R]], tuple[int, int, int, T]] = {}
                futures_set: set[Future[_WorkerResult[R]]] = set()
                submission_counter = 0

                for idx, item in enumerate(data):
                    slot = slots[idx]
                    f = executor.submit(
                        worker,
                        parent_overrides,
                        submission_counter,
                        idx,
                        item,
                        slot,
                        slot.generation,
                    )
                    futures_map[f] = (submission_counter, idx, slot.generation, item)
                    futures_set.add(f)
                    submission_counter += 1

                pbar = tqdm.tqdm(
                    total=len(data),
                    dynamic_ncols=True,
                    disable=self.disable_progress_bar,
                    file=sys.stdout,
                )

                while futures_set and not self.cancel_jobs.is_set():
                    done, not_done = wait(futures_set, timeout=1, return_when=FIRST_COMPLETED)
                    for f in done:
                        futures_set.remove(f)
                        try:
                            index, outcome = f.result()
                        except Exception:
                            logger.exception("Parallel worker raised an unexpected exception")
                            continue
                        else:
                            if outcome == job_cancelled or outcome == stale_attempt:
                                continue
                            _, index, generation, _item = futures_map[f]
                            slot = slots[index]
                            if slot.settle(generation):
                                # This is the single authoritative verdict for
                                # the slot; an exception finalizes it as failure.
                                # Restore R after excluding markers; ty otherwise
                                # infers a narrower R incompatible with results.
                                self._process_outcome(
                                    results, index, cast(R | Exception | None, outcome)
                                )
                                self._report_progress(pbar, results, len(data))

                    # Check stragglers if few remain
                    if (
                        0 < self.timeout
                        and not self.cancel_jobs.is_set()
                        and len(not_done) <= self.straggler_limit
                    ):
                        now = time.time()
                        for f in list(not_done):
                            if f not in futures_map:
                                continue
                            submission_id, idx, generation, item = futures_map[f]
                            slot = slots[idx]
                            # Only the authoritative RUNNING attempt is eligible;
                            # the state transition below enforces at most one
                            # resubmission per sample.
                            if slot.state is not _SlotState.RUNNING or generation != slot.generation:
                                continue
                            with start_time_lock:
                                started_at = start_time_map.get(submission_id)
                            if started_at is None or (now - started_at) < self.timeout:
                                continue
                            # Mark the original attempt abandoned BEFORE submitting
                            # the replacement so its late outcome is void.
                            new_generation = slot.abandon()
                            if new_generation is None:
                                continue
                            logger.info(
                                "Straggler at index %s ran for %.1fs (timeout %.1fs); "
                                "abandoning attempt %s and resubmitting once.",
                                idx,
                                now - started_at,
                                self.timeout,
                                generation,
                            )
                            try:
                                nf = executor.submit(
                                    worker,
                                    parent_overrides,
                                    submission_counter,
                                    idx,
                                    item,
                                    slot,
                                    new_generation,
                                )
                            except RuntimeError:
                                # The pool is shutting down (e.g. interpreter
                                # teardown on long evals). Resubmission is
                                # best-effort: the slot settles as a failure via
                                # the returned None rather than crashing the eval.
                                logger.warning(
                                    "Could not resubmit straggler at index %s: "
                                    "the executor is shutting down.",
                                    idx,
                                )
                                continue
                            futures_map[nf] = (submission_counter, idx, new_generation, item)
                            futures_set.add(nf)
                            submission_counter += 1

                pbar.close()

        finally:
            # Avoid waiting on leftover tasks that no longer matter
            executor.shutdown(wait=False)

        if self.cancel_jobs.is_set():
            logger.warning("Execution cancelled due to errors or interruption.")
            raise Exception("Execution cancelled due to errors or interruption.")

        return [None if result is _UNSET else result for result in results]

    def _process_outcome(
        self, results: list[R | _ResultState | None], idx: int, outcome: R | Exception | None
    ) -> None:
        """Store a single outcome and track errors."""
        if isinstance(outcome, Exception):
            self._record_failure(idx, outcome)
        else:
            results[idx] = outcome

    def _report_progress(self, pbar: tqdm.tqdm, results: Collection[Any], total: int) -> None:
        """Compute progress; compare_results opts into dynamically shaped, score-bearing results."""
        if self.compare_results:
            vals = [result[-1] for result in results if result is not _UNSET and result is not None]
            self._update_progress(pbar, sum(vals), len(vals))
        else:
            self._update_progress(
                pbar,
                len([result for result in results if result is not _UNSET]),
                total,
            )

    def _update_progress(self, pbar: tqdm.tqdm, nresults: float, ntotal: int) -> None:
        if self.compare_results:
            pct = round(100 * nresults / ntotal, 1) if ntotal else 0
            pbar.set_description(f"Average Metric: {nresults:.2f} / {ntotal} ({pct}%)")
        else:
            pbar.set_description(f"Processed {nresults} / {ntotal} examples")
        pbar.update()
