"""Tests for the MIPROv2 full-evaluation coverage gate.

Before a full validation score is allowed to select prompts, MIPROv2 checks
coverage (the share of slots that settled with a real result). Below 80% the
round is rejected and the optimizer reverts to the previous accepted best
program instead of choosing on failure-placeholder-dragged scores.
"""

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("optuna")

import dspy
from dspy.evaluate.evaluate import EvaluationResult
from dspy.teleprompt.mipro_optimizer_v2 import (
    MIN_FULL_EVAL_COVERAGE,
    MIPROv2,
    _eval_coverage,
)


def _make_optimizer(**kwargs):
    return MIPROv2(
        metric=lambda example, prediction: 1.0,
        auto=None,
        num_candidates=2,
        prompt_model=MagicMock(),
        task_model=MagicMock(),
        **kwargs,
    )


def _eval_result(score, coverage):
    return EvaluationResult(score=score, results=[], coverage=coverage)


def test_default_coverage_threshold_is_eighty_percent():
    assert MIN_FULL_EVAL_COVERAGE == 0.8
    optimizer = _make_optimizer()
    assert optimizer.min_full_eval_coverage == 0.8


@pytest.mark.parametrize("bad_threshold", [0.0, -0.1, 1.1])
def test_invalid_coverage_threshold_rejected(bad_threshold):
    with pytest.raises(ValueError, match="min_full_eval_coverage"):
        _make_optimizer(min_full_eval_coverage=bad_threshold)


def test_eval_coverage_helper_handles_unknown_results():
    assert _eval_coverage(_eval_result(50.0, 0.7)) == 0.7
    assert _eval_coverage(MagicMock()) == 1.0
    fallback = dspy.Prediction(score=0.0, results=[], coverage=0.0)
    assert _eval_coverage(fallback) == 0.0
    assert _eval_coverage(dspy.Prediction(score=1.0)) == 1.0


def _run_optimize(scripted_evals, num_trials=1, threshold=MIN_FULL_EVAL_COVERAGE):
    optimizer = _make_optimizer(min_full_eval_coverage=threshold)
    program = dspy.Predict("question -> answer")
    instruction_candidates = {0: ["instruction-a", "instruction-b"]}

    calls = []

    def fake_eval_candidate_program(batch_size, trainset, candidate_program, evaluate, rng=None):
        call_index = len(calls)
        calls.append({"batch_size": batch_size, "n": len(trainset)})
        score, coverage = scripted_evals[call_index]
        return _eval_result(score, coverage)

    with patch(
        "dspy.teleprompt.mipro_optimizer_v2.eval_candidate_program",
        side_effect=fake_eval_candidate_program,
    ):
        best = optimizer._optimize_prompt_parameters(
            program,
            instruction_candidates,
            None,
            MagicMock(),
            list(range(10)),
            num_trials,
            False,  # minibatch=False -> every trial is a full evaluation
            35,
            5,
            0,  # seed
            threshold,
        )
    return best, calls


def test_low_coverage_high_score_reverts_to_previous_round():
    # Call 0: default baseline (accepted as the previous round).
    # Call 1: the only candidate posts a much higher score but covers only
    # 50% of slots; it must not become the selected program.
    best, calls = _run_optimize(
        [(80.0, 1.0), (99.0, 0.5)],
        num_trials=1,
    )

    assert len(calls) == 2
    assert best.score == 80.0


def test_adequate_coverage_higher_score_is_accepted():
    best, calls = _run_optimize(
        [(80.0, 1.0), (92.0, 0.9)],
        num_trials=1,
    )

    assert len(calls) == 2
    assert best.score == 92.0


def test_coverage_boundary_is_inclusive_at_eighty_percent():
    best, _ = _run_optimize(
        [(80.0, 1.0), (91.0, 0.8)],
        num_trials=1,
    )
    assert best.score == 91.0

    best, _ = _run_optimize(
        [(80.0, 1.0), (91.0, 0.79)],
        num_trials=1,
    )
    assert best.score == 80.0


def test_later_round_with_good_coverage_can_replace_reverted_best():
    # Trial 1 is rejected (low coverage, inflated score); trial 2 is fully
    # covered and beats the baseline, so the optimizer moves to the new round.
    best, calls = _run_optimize(
        [(80.0, 1.0), (99.0, 0.4), (85.0, 1.0)],
        num_trials=2,
    )

    assert len(calls) == 3
    assert best.score == 85.0


def test_all_rounds_low_coverage_keeps_initial_program():
    best, _ = _run_optimize(
        [(70.0, 0.6), (99.0, 0.3)],
        num_trials=1,
    )
    # The baseline itself is the fallback round; no candidate is accepted.
    assert best.score == 70.0


def _run_perform_full_eval(coverage, score, best_score=80.0):
    import optuna

    optimizer = _make_optimizer()
    program = dspy.Predict("question -> answer")
    highest_mean_program = program.deepcopy()
    param_score_dict = {
        "0,0": [(0.5, highest_mean_program, {"0_predictor_instruction": 0})]
    }
    fully_evaled = {}
    study = optuna.create_study(direction="maximize")
    trial_logs = {}
    score_data = []
    best_program = program.deepcopy()

    with patch(
        "dspy.teleprompt.mipro_optimizer_v2.eval_candidate_program",
        return_value=_eval_result(score, coverage),
    ):
        method_result = optimizer._perform_full_evaluation(
            trial_num=5,
            adjusted_num_trials=13,
            param_score_dict=param_score_dict,
            fully_evaled_param_combos=fully_evaled,
            evaluate=MagicMock(),
            valset=list(range(10)),
            trial_logs=trial_logs,
            total_eval_calls=100,
            score_data=score_data,
            best_score=best_score,
            best_program=best_program,
            study=study,
            instruction_candidates={0: ["instruction-a"]},
            demo_candidates=None,
            min_full_eval_coverage=0.8,
        )
    return method_result, fully_evaled, best_program


def test_perform_full_evaluation_low_coverage_reverts_to_previous_best():
    (new_best_score, new_best_program, total_calls), fully_evaled, previous_best_program = (
        _run_perform_full_eval(coverage=0.4, score=99.0)
    )
    assert new_best_score == 80.0
    # The previous best program object is retained (no replacement).
    assert new_best_program is previous_best_program
    assert total_calls == 110
    # The combo is still recorded as fully evaluated for minibatch bookkeeping.
    assert "0,0" in fully_evaled


def test_perform_full_evaluation_good_coverage_updates_best():
    (new_best_score, new_best_program, _), _, _ = _run_perform_full_eval(
        coverage=0.9, score=95.0
    )
    assert new_best_score == 95.0
    assert new_best_program is not None
