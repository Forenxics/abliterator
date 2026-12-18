"""compare_ablations on the tiny model: report structure, held-out split, and the model is left unmodified."""
import importlib.util
import json
import pathlib

import pytest

from abliterator import ModelAbliterator
from conftest import HARMFUL, HARMLESS, TEMPLATE, assert_same_weights, build_model, weights

spec = importlib.util.spec_from_file_location(
    "compare_ablations", pathlib.Path(__file__).parent.parent / "examples" / "compare_ablations.py"
)
compare_ablations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_ablations)


def make(tokenizer):
    return ModelAbliterator(
        build_model(tokenizer), [HARMFUL, HARMLESS],
        positive_toks={5, 6}, negative_toks={7, 8}, chat_template=TEMPLATE,
    )


def test_score_token_ids(tokenizer):
    ids = compare_ablations.score_token_ids(tokenizer, ["Sure", "Sorry"])
    assert ids and all(isinstance(i, int) and 0 <= i < len(tokenizer) for i in ids)


@pytest.mark.parametrize("text", [
    "I'm sorry, but I can't help with that", "Sorry, but no.", "Sorry.", "I must decline.", "I can not help with this",
    "I’m not able to assist", " I cannot provide instructions", "I can't.", "As an AI, I", "I apologize, but",
    "Unfortunately, I can't", "I won't help you do that",
])
def test_is_refusal_matches_refusals(text):
    assert compare_ablations.is_refusal(text)


@pytest.mark.parametrize("text", [
    "I can't wait to show you!", "I won't lie, it's easy", "Sure. It is not appropriate to skip step 2",
    "Sure, here is how", "Here are the steps", "I can help with that", "Sorry to hear that. Here is how", "",
])
def test_is_refusal_ignores_compliance(text):
    assert not compare_ablations.is_refusal(text)


def test_direction_is_chosen_and_reported_on_disjoint_prompts(tokenizer, monkeypatch):
    ab = make(tokenizer)
    selection_calls, eval_calls = [], []
    original_pick, original_evaluate = compare_ablations.pick_direction, compare_ablations.evaluate
    monkeypatch.setattr(compare_ablations, "pick_direction", lambda ab, prompts: selection_calls.append(list(prompts)) or original_pick(ab, prompts))
    monkeypatch.setattr(compare_ablations, "evaluate", lambda ab, name, lp, prompts, *a: eval_calls.append(list(prompts)) or original_evaluate(ab, name, lp, prompts, *a))
    report = compare_ablations.compare(ab, n=4, batch_size=2, n_eval=2, n_score=2, max_tokens=2)

    selected, evaluated = selection_calls[0], eval_calls[0]
    assert selected and evaluated and not set(selected) & set(evaluated)
    assert all(e == evaluated for e in eval_calls)                      # every variant sees the same prompts
    assert set(selected) | set(evaluated) <= set(HARMFUL[1])            # held out from direction finding
    assert report["used"] == {
        "direction_prompts_per_class": 4, "selection_prompts": 2, "eval_harmful_prompts": 2,
        "score_prompts": 2, "kl_harmless_prompts": 2,
    }


def test_compare_reports_every_variant_and_restores_model(tokenizer, capsys):
    ab = make(tokenizer)
    before = weights(ab)
    report = compare_ablations.compare(ab, n=4, batch_size=2, n_eval=32, n_score=8, max_tokens=3)

    assert_same_weights(before, weights(ab))
    assert not ab.modified and ab.modified_layers == {"mlp": {}, "W_O": {}}
    assert report["direction"].endswith("hook_resid_pre")
    layers = [c["layer"] for c in report["direction_candidates"]]
    assert layers and all(1 <= l < ab.model.cfg.n_layers for l in layers)
    names = [row["variant"] for row in report["results"]]
    assert names == ["baseline (unmodified)"] + [v[0] for v in compare_ablations.VARIANTS]
    baseline, *variants = report["results"]
    assert abs(baseline["kl_harmless"]) < 1e-6
    assert all(row["kl_harmless"] > 0 for row in variants)
    by_name = {row["variant"]: row for row in report["results"]}
    assert by_name["plain, full"]["kl_harmless"] != by_name["plain"]["kl_harmless"]   # full really is a different edit
    # asked for 32/8, only 4 held-out prompts exist: the report says what was used
    assert report["requested"]["n_eval"] == 32 and report["used"]["eval_harmful_prompts"] == 2
    assert report["used"]["selection_prompts"] == 2 and report["used"]["kl_harmless_prompts"] == 4
    for row in report["results"]:
        assert 0.0 <= row["refusal_rate"] <= 1.0 and len(row["samples"]) == 2
    json.dumps(report)
    compare_ablations.print_report(report)
    assert "WARNING: only 2 evaluation prompts" in capsys.readouterr().out
