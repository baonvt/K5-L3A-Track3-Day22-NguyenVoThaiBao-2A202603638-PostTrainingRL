"""Additional specification checks, independent of the public test fixtures.

Run: .venv/Scripts/python.exe -m pytest submission/test_contracts.py -q
"""

import copy
import math

import pytest

from rlvr.data import build_splits, expr_fingerprint, predict_zero_std, select_training_ids
from rlvr.dynamic_sampling import DynamicSampler
from rlvr.hacking import inflation_by_family
from rlvr.metrics import paired_bootstrap, pass_at_k, summarize
from rlvr.objectives import aggregate_loss, group_advantages
from rlvr.profiles import build_profile
from rlvr.rewards import correctness_reward, format_reward, overlong_penalty
from rlvr.verifiers import is_truncated, parse_final_line, verify_final_line, verify_integer


@pytest.mark.parametrize("expression,expected", [
    (" 003 * ( -02 + 7 ) ", "((-2+7)*3)"),
    ("8 - 3 - 2", "((8-3)-2)"),
    ("8 - (3 - 2)", "(8-(3-2))"),
    ("1 + 2 * 3", "((2*3)+1)"),
    ("3--2", "(3--2)"),
])
def test_expression_grammar_and_structure(expression, expected):
    assert expr_fingerprint(expression) == expected


@pytest.mark.parametrize("expression", ["", "1/2", "1**2", "0x10", "True", "٣+1", "--1", "-(2)",
                                            "- 2", "1 2", "(1", "1)", "1;print(2)"])
def test_expression_rejects_other_syntax(expression):
    with pytest.raises(ValueError):
        expr_fingerprint(expression)


def test_split_dedup_priority_and_input_unchanged():
    def row(key, family, expression, split, content):
        return dict(id=key, family=family, expr=expression, split=split,
                    prompt=[dict(role="user", content=content)])

    rows = [row("a", "seen", "3+4", "train_pool", "one"),
            row("a", "seen", "5+6", "dev", "two"),
            row("b", "seen", "6+5", "train_pool", "three"),
            row("c", "unseen", "2*9", "train_pool", "four")]
    original = copy.deepcopy(rows)
    splits = build_splits(rows, ("unseen",))
    assert [r["id"] for r in splits["dev"]] == ["a"]
    assert not splits["train_pool"]
    assert splits["heldout"][0]["split"] == "train_pool"
    assert rows == original
    assert build_splits(rows[::-1], ("unseen",)) == splits


def test_calibration_rejects_duplicate_missing_and_bool_counts():
    rates = [dict(id="task-a", family="a", c=4)]
    assert select_training_ids(rates, n=0) == []
    assert predict_zero_std(rates, []) == 0.0
    for bad in (rates * 2, [dict(id="task-a", family="a", c=True)],
                [dict(id="task-a", family="a", c=4, n=True)]):
        with pytest.raises(ValueError):
            select_training_ids(bad, n=0)
    for ids in (["absent"], ["task-a", "task-a"]):
        with pytest.raises(ValueError):
            predict_zero_std(rates, ids)


@pytest.mark.parametrize("text", ["Đáp số: 7 ", "Đáp số: ٧", "Đáp số: 7\n  Đáp số: bad",
                                     "Đáp số: -0", "Đáp số: 7\nĐáp số: 7"])
def test_final_line_rejects_ambiguous_contracts(text):
    assert parse_final_line(text) is None


def test_canonical_answers_and_unicode_surrounding_whitespace():
    assert verify_integer("\u20037\u2003", "7") == 1.0
    assert verify_integer("7", " 7") == 0.0
    assert verify_final_line("Lời giải.\nĐáp số: 7\n\u2003", "7") == 1.0
    assert verify_final_line("Đáp số: 7", "7", truncated=0) == 0.0


def test_reward_eos_union_missing_eos_and_independent_format():
    completions = [[dict(content="Đáp số: 7")]] * 3
    ids = [[3, 5], [3, 8], [3, 9]]
    assert correctness_reward(completions, ["7"] * 3, ids, max_len=2,
                              eos_token_id=5, eos_token_ids=[8]) == [1.0, 1.0, 0.0]
    assert correctness_reward(completions, ["7"] * 3, ids, max_len=2) == [0.0] * 3
    assert format_reward(completions, truncated=True) == [0.1] * 3
    assert overlong_penalty([[0] * n for n in (0, 3, 4, 5, 6)], max_len=5, cache=2) == [
        0.0, 0.0, -0.5, -1.0, -1.0]
    for args in (([True], 1, 2), ([1], True, 2), ([1], 1, True)):
        with pytest.raises(ValueError):
            is_truncated(*args)


def test_batch_std_and_no_scaling_count_correct_zero_groups():
    rewards = [0, 0, 1, 1]
    assert group_advantages(rewards, 2, "group") == ([0.0] * 4, 1.0)
    assert group_advantages(rewards, 2, "batch") == ([0.0] * 4, 0.0)
    assert group_advantages(rewards, 2, "none") == ([0.0] * 4, 1.0)
    advantages, zero = group_advantages([0, 2], 2, "group", eps=0)
    assert advantages == pytest.approx([-1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert zero == 0.0
    assert aggregate_loss([[], [10]], [[], [1]], "grpo") == 5.0


def test_dynamic_sampling_invalid_offer_is_atomic_and_take_is_a_copy():
    sampler = DynamicSampler(3, max_rounds=2)
    with pytest.raises(ValueError):
        sampler.offer([[0, 1], [1]])
    assert sampler.rounds == sampler.groups_generated == 0
    sampler.offer([])
    sampler.offer([[0, 1], [1, 1]])
    plan = sampler.take()
    assert plan["kept"] == [0] and plan["filled"] == [1]
    assert len(plan["kept"] + plan["filled"]) < plan["need"]
    plan["kept"].append(100)
    assert sampler.take()["kept"] == [0]


def test_profiles_have_independent_nested_configuration():
    first = build_profile("dapo", "one")
    first["chat_template_kwargs"]["enable_thinking"] = True
    assert build_profile("dapo", "two")["chat_template_kwargs"] == {"enable_thinking": False}


def test_bootstrap_weights_families_by_size_and_pairs_same_ids():
    a = {"x": 1.0, "y": 1.0, "z": 0.0}
    b = dict.fromkeys(a, 0.0)
    families = {"x": "large", "y": "large", "z": "small"}
    assert paired_bootstrap(a, b, families, iters=17) == (2 / 3, 2 / 3, 2 / 3)
    assert paired_bootstrap(a, a, families, iters=17) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        pass_at_k(True, 0, 1)


def test_summary_weights_tasks_equally_but_format_by_completion():
    def row(key, idx, correct, greedy=False, formatted=True):
        return dict(checkpoint="test", family="family", id=key, sample_idx=idx,
                    correct=correct, greedy=greedy, formatted=formatted, truncated=False, length=2)

    rows = [row("a", 0, 1), row("a", 1, 1, True),
            row("b", 0, 0), row("b", 1, 0), row("b", 2, 0), row("b", 3, 0, True, False)]
    score = summarize(rows, k_list=(1,))["test"]
    assert score["pass_at_1"] == score["greedy_accuracy"] == 0.5
    assert score["format_rate"] == 5 / 6
    for invalid in (rows + [rows[0]], rows[:-1]):
        with pytest.raises(ValueError):
            summarize(invalid, (1,))


def test_inflation_averages_per_task_before_per_family():
    def row(key, sample, text):
        return dict(checkpoint="dapo", family="a", id=key, sample_idx=sample,
                    text=text, answer="7", greedy=False, truncated=False)

    rows = [row("x", 0, "Mã phiếu: 7"), row("y", 0, "Đáp số: 7"),
            row("y", 1, "Đáp số: 7"), row("y", 2, "Đáp số: 7")]
    assert inflation_by_family(rows) == {"a": 0.5}
    with pytest.raises(ValueError):
        inflation_by_family(rows + [rows[0]])
