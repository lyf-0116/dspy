"""Regression tests for the forward-only per-sample state machine in ParallelExecutor.

These cover the straggler resubmission races described in the MIPROv2
evaluation incident: an abandoned original attempt must not race the
resubmitted attempt for the slot, and an exception from the authoritative
attempt finalizes the slot exactly once.
"""

import collections
import threading
import time

import pytest

from dspy.utils.parallelizer import ParallelExecutor, _SlotState, _SlotStateHolder


def test_slot_state_machine_is_forward_only_and_generation_guarded():
    slot = _SlotStateHolder()

    assert slot.state is _SlotState.RUNNING
    assert slot.generation == 0
    assert slot.claim(0) is True
    # A stale generation can never claim the slot.
    assert slot.claim(1) is False

    new_generation = slot.abandon()
    assert new_generation == 1
    assert slot.state is _SlotState.RETRYING
    # Resubmission happens at most once per slot.
    assert slot.abandon() is None
    # The abandoned first attempt is now stale both at entry and at settlement.
    assert slot.claim(0) is False
    assert slot.claim(1) is True
    assert slot.settle(0) is False

    assert slot.settle(1) is True
    assert slot.state is _SlotState.FINALIZED
    assert slot.claim(1) is False
    assert slot.settle(1) is False
    assert slot.abandon() is None


def test_authoritative_retry_exception_finalizes_slot_once():
    """The resubmitted (authoritative) attempt fails; the late original succeeds.

    The old code recorded the exception in failed_indices while leaving the
    slot unset, so the late success filled it and the index was both failed
    and successful. The new machine makes the retry's exception the final
    verdict and discards the abandoned original's success.
    """
    calls = collections.Counter()

    def task(item):
        attempt = calls[item] + 1
        calls[item] = attempt
        if item == 0:
            if attempt == 1:
                # Original straggler: still in flight when the timeout scan fires.
                time.sleep(1.3)
                return ("late-original", 1.0)
            # Resubmitted attempt fails fast and is the authoritative verdict.
            time.sleep(0.05)
            raise RuntimeError("retry boom")
        time.sleep(0.01)
        return (item, 1.0)

    executor = ParallelExecutor(
        num_threads=4,
        timeout=0.2,
        straggler_limit=3,
        disable_progress_bar=True,
        max_errors=10,
    )

    results = executor.execute(task, [0, 1, 2])

    assert results == [None, (1, 1.0), (2, 1.0)]
    assert executor.failed_indices == [0]
    assert len(executor.exceptions_map) == 1
    assert isinstance(executor.exceptions_map[0], RuntimeError)
    assert str(executor.exceptions_map[0]) == "retry boom"
    # The in-flight original call cannot be revoked in a thread pool, so the
    # sample is still invoked twice; the accounting is nevertheless unified.
    assert calls[0] == 2
    assert calls[1] == 1
    assert calls[2] == 1


def test_late_outcome_of_abandoned_attempt_is_discarded_after_retry_success():
    """A slow original is abandoned; the retry succeeds; the original then raises."""
    calls = collections.Counter()
    release_original = threading.Event()
    retry_entered = threading.Event()

    def task(item):
        attempt = calls[item] + 1
        calls[item] = attempt
        if item == 0:
            if attempt == 1:
                # Hold the original until the retry has settled the slot.
                if not release_original.wait(15):
                    raise TimeoutError("test did not release the original attempt")
                raise RuntimeError("abandoned original failed late")
            retry_entered.set()
            return ("retry-result", 0.75)
        return (item, 1.0)

    def release_after_retry():
        # Only release the voided original once the replacement is running.
        assert retry_entered.wait(10)
        release_original.set()

    releaser = threading.Thread(target=release_after_retry, daemon=True)
    releaser.start()

    executor = ParallelExecutor(
        num_threads=4,
        timeout=0.2,
        straggler_limit=3,
        disable_progress_bar=True,
        max_errors=10,
    )
    results = executor.execute(task, [0, 1])

    assert results[0] == ("retry-result", 0.75)
    assert results[1] == (1, 1.0)
    # The abandoned attempt's late exception must not count as a slot failure.
    assert executor.failed_indices == []
    assert executor.exceptions_map == {}
    assert calls[0] == 2
    releaser.join(timeout=5)


@pytest.mark.parametrize("run", range(2))
def test_slot_verdict_is_deterministic_regardless_of_completion_order(run):
    """Two concurrent attempts return different scores; only the authoritative
    (resubmitted) attempt may decide the slot, so repeated runs agree."""
    calls = collections.Counter()
    release_original = threading.Event()
    retry_entered = threading.Event()

    def task(item):
        attempt = calls[item] + 1
        calls[item] = attempt
        if item == 0:
            if attempt == 1:
                release_original.wait(15)
                return ("old-attempt", 0.0)
            retry_entered.set()
            return ("new-attempt", 1.0)
        time.sleep(0.01)
        return (item, 1.0)

    def release_later():
        retry_entered.wait(10)
        release_original.set()

    threading.Thread(target=release_later, daemon=True).start()

    executor = ParallelExecutor(
        num_threads=4,
        timeout=0.2,
        straggler_limit=3,
        disable_progress_bar=True,
        max_errors=10,
    )
    results = executor.execute(task, [0, 1, 2])

    assert results[0] == ("new-attempt", 1.0)
    assert executor.failed_indices == []


def test_stale_attempt_exception_does_not_trip_max_errors():
    """Errors from voided duplicate attempts must not cancel the whole batch once
    the authoritative retry has succeeded."""
    calls = collections.Counter()
    release_original = threading.Event()
    retry_entered = threading.Event()

    def task(item):
        attempt = calls[item] + 1
        calls[item] = attempt
        if item == 0:
            if attempt == 1:
                release_original.wait(15)
                raise RuntimeError("stale original error")
            retry_entered.set()
            return item
        time.sleep(0.01)
        return item

    threading.Thread(
        target=lambda: (retry_entered.wait(10), release_original.set()),
        daemon=True,
    ).start()

    # max_errors=1 would cancel under the old per-attempt accounting.
    executor = ParallelExecutor(
        num_threads=4,
        timeout=0.2,
        straggler_limit=3,
        disable_progress_bar=True,
        max_errors=1,
    )
    results = executor.execute(task, [0, 1, 2])

    assert results == [0, 1, 2]
    assert executor.failed_indices == []
