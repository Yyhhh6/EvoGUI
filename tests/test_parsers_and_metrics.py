from src.eval.metrics import summarize
from src.prompts.action import parse_action_response
from src.prompts.ordering import parse_ordering_response
from src.prompts.transition import parse_transition_response


def test_strict_ordering_json_permutation():
    assert parse_ordering_response('{"order": [2, 3, 1]}', 3) == [1, 2, 0]
    assert parse_ordering_response('{"order": [1, 1, 2]}', 3) is None


def test_current_action_and_transition_parsers():
    assert parse_action_response(
        '{"action": "type", "value": "hello", "confidence": 0.9}',
        ["click", "type", "select"],
    ) == ("type", "hello", 0.9)
    assert parse_transition_response('{"answer": "B", "confidence": 1}', 2) == (1, 1.0)


def test_summary_counts_null_predictions_as_incorrect():
    summary = summarize([
        {"task": "ordering", "pred": None, "gold": [0, 1], "k": 2},
        {"task": "ordering", "pred": [0, 1], "gold": [0, 1], "k": 2},
    ])
    assert summary["ordering"]["exact_accuracy"] == 0.5
    # Characterizes the current protocol: Kendall is conditional on parsing.
    assert summary["ordering"]["mean_kendall_tau"] == 1.0
