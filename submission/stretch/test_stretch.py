import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.dr_grpo import dr_grpo_loss
from submission.stretch.json_verifier import verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    (' \n{"net_quantity": -12}\t', "-12"),
    ('{"net_quantity": 0}', "0"),
])
def test_json_accepts_correct_integers(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 9, "net_quantity": 12}',
    '{"net_quantity": 12, "net_quantity": 12}',
    '{"net_quantity": 9, "net_\\u0071uantity": 12}',
    '{"net_quantity": true}', '{"net_quantity": false}',
    '{"net_quantity": 12.0}', '{"net_quantity": "12"}',
    '{"net_quantity": null}', '{"net_quantity": NaN}',
    '{"net_quantity": Infinity}', '{"net_quantity": 13}',
    '{"net_quantity": 012}', '{"net_quantity": 12, "extra": 0}',
    '[{"net_quantity": 12}]', '{}', '12',
    '{"net_quantity": 12} {"net_quantity": 12}',
])
def test_json_rejects_ambiguous_or_wrong_values(text):
    assert verify_json(text, "12") == 0.0


def test_json_rejects_bool_even_when_it_equals_integer_one():
    assert verify_json('{"net_quantity": true}', "1") == 0.0
    assert verify_json('{"net_quantity": false}', "0") == 0.0
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0


def test_dr_grpo_hand_calculation():
    losses, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert dr_grpo_loss(losses, mask, 4) == 0.25
    assert aggregate_loss(losses, mask, "grpo") == 0.0
    assert aggregate_loss(losses, mask, "dapo") == 0.5


def test_dr_grpo_mask_and_padding_do_not_change_numerator():
    assert dr_grpo_loss([[-1, 99], [1, 1, 1, -99]], [[1, 0], [1, 1, 1, 0]], 4) == 0.25
    assert dr_grpo_loss([], [], 4) == 0.0
    assert dr_grpo_loss([[], [9]], [[], [0]], 4) == 0.0


def test_dr_grpo_rejects_invalid_masks_or_lengths():
    for bad_length in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            dr_grpo_loss([[1]], [[1]], bad_length)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1, 2]], [[1, 1]], 1)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[True]], 2)
