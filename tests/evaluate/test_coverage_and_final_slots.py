"""Tests for finalized-slot aggregation and evaluation coverage.

The evaluation score always keeps one denominator position per devset example;
a slot whose authoritative attempt fails (or whose straggler retry fails) is
scored with ``failure_score``. ``coverage`` reports the share of slots that
settled with a real result so the optimizer can gate full-eval selection.
"""

import collections
import threading
import time

import pytest

import dspy
from dspy.evaluate.evaluate import Evaluate


def make_examples(values):
    return [dspy.Example(x=value, answer=value).with_inputs("x") for value in values]


class ControlledFailureProgram(dspy.Module):
    """Fails deterministically for a configured input value."""

    def __init__(self, failing_x: int):
        super().__init__()
        self.failing_x = failing_x

    def forward(self, x):
        if x == self.failing_x:
            raise RuntimeError(f"controlled failure for x={x}")
        return dspy.Prediction(answer=f"ok-{x}")


class StragglerRaceProgram(dspy.Module):
    """Simulates the resubmission race for x=0 with attempt-aware behavior."""

    def __init__(self, retry_outcome: str = "error", release_original: threading.Event | None = None):
        super().__init__()
        self.calls = collections.Counter()
        self.lock = threading.Lock()
        self.retry_outcome = retry_outcome
        self.release_original = release_original
        self.retry_entered = threading.Event()

    def forward(self, x):
        with self.lock:
            attempt = self.calls[x] + 1
            self.calls[x] = attempt
        if x != 0:
            return dspy.Prediction(answer=f"ok-{x}")
        if attempt == 1:
            if self.release_original is not None:
                self.release_original.wait(15)
                return dspy.Prediction(answer="late-original")
            time.sleep(1.3)
            return dspy.Prediction(answer="late-original")
        time.sleep(0.05)
        self.retry_entered.set()
        if self.retry_outcome == "error":
            raise RuntimeError("retry attempt failed")
        return dspy.Prediction(answer="retry-success")


def test_evaluate_coverage_and_failure_score_denominator():
    examples = make_examples([0, 1, 2, 3, 4])
    evaluator = Evaluate(
        devset=examples,
        metric=lambda example, prediction: 1.0,
        num_threads=4,
        max_errors=10,
        display_progress=False,
        failure_score=0.25,
    )

    result = evaluator(ControlledFailureProgram(failing_x=2))

    # 4 of 5 slots produced a real result; the failing slot is a final verdict.
    assert result.coverage == pytest.approx(0.8)
    assert [score for _, _, score in result.results] == [1.0, 1.0, 0.25, 1.0, 1.0]
    assert result.score == round(100 * (4 * 1.0 + 0.25) / 5, 2)


def test_evaluate_straggler_retry_exception_is_the_final_slot_verdict():
    """End-to-end: the authoritative retry raises; the late original succeeds.

    The sample must be counted exactly once: as a failure placeholder in the
    denominator, never as a success from the voided original attempt.
    """
    examples = make_examples([0, 1])
    program = StragglerRaceProgram(retry_outcome="error")
    evaluator = Evaluate(
        devset=examples,
        metric=lambda example, prediction: 1.0,
        num_threads=4,
        max_errors=10,
        display_progress=False,
        timeout=0.2,
        straggler_limit=3,
        failure_score=0.0,
    )

    result = evaluator(program)

    assert result.coverage == pytest.approx(0.5)
    assert [score for _, _, score in result.results] == [0.0, 1.0]
    assert result.score == 50.0
    # Both attempts ran (the in-flight original cannot be revoked), but only
    # the authoritative retry's verdict aggregated into the slot.
    assert program.calls[0] == 2


def test_evaluate_straggler_retry_success_rescues_slow_sample():
    """When the resubmitted attempt succeeds, the slot keeps its real score and
    coverage stays at 1.0 even though the abandoned original finishes later."""
    examples = make_examples([0, 1])
    release_original = threading.Event()
    program = StragglerRaceProgram(retry_outcome="success", release_original=release_original)
    evaluator = Evaluate(
        devset=examples,
        metric=lambda example, prediction: 1.0,
        num_threads=4,
        max_errors=10,
        display_progress=False,
        timeout=0.2,
        straggler_limit=3,
        failure_score=0.0,
    )

    def release_after_retry():
        assert program.retry_entered.wait(10)
        release_original.set()

    threading.Thread(target=release_after_retry, daemon=True).start()

    result = evaluator(program)

    assert result.coverage == 1.0
    assert [score for _, _, score in result.results] == [1.0, 1.0]
    assert result.score == 100.0
    assert program.calls[0] == 2


def test_evaluate_timeout_zero_has_full_coverage_with_single_call():
    """timeout=0 disables resubmission: a slow sample is invoked once and
    settles normally (the behavior users relied on for stable runs)."""
    examples = make_examples([0, 1])
    program = StragglerRaceProgram(retry_outcome="success")
    # The first (and only) attempt sleeps 1.3s in this program when no event.
    evaluator = Evaluate(
        devset=examples,
        metric=lambda example, prediction: 1.0,
        num_threads=4,
        max_errors=10,
        display_progress=False,
        timeout=0,
        failure_score=0.0,
    )

    result = evaluator(program)

    assert result.coverage == 1.0
    assert result.score == 100.0
    assert program.calls[0] == 1
