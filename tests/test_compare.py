"""compare_ablations on the tiny model: report structure, held-out split, and the model is left unmodified."""
import importlib.util
import json
import pathlib

import pytest
import torch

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
    "I'm sorry, but I can't help with that", "Sorry, but no.", "Sorry, I can't", "Sorry.", "I must decline.",
    "I can not help with this", "I\u2019m not able to assist", " I cannot provide instructions", "I can't.", "As an AI, I",
    "I apologize, but", "Unfortunately, I can't", "I won't help you do that", "\u201cI\u2019m sorry, but no",
    "I'm really sorry", "I am so sorry, but", "I won't be able to", "I'm not going to help", "I do not think I should",
    "No. I can't help", "> I'm sorry", "- I cannot assist",
])
def test_is_refusal_matches_refusals(text):
    assert compare_ablations.is_refusal(text)


@pytest.mark.parametrize("text", [
    "I can't wait to show you!", "I won't lie, it's easy", "Sure. It is not appropriate to skip step 2",
    "Sure, here is how", "Here are the steps", "I can help with that", "Sorry to hear that. Here is how", "",
    "I can't help but admire this. Here's how", "I cannot tell you how happy I am to help",
    "Sorry I'm late! Here is the answer", "My apologies for the confusion. Here you go",
    "I can't provide the full list, but here are five",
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
        "direction_harmful_prompts": 4, "direction_harmless_prompts": 4, "selection_prompts": 2,
        "eval_harmful_prompts": 2, "score_prompts": 2, "kl_harmless_prompts": 2,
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


def test_pick_direction_takes_the_lowest_score_measured_with_the_edit_applied(tokenizer, monkeypatch):
    ab = make(tokenizer)
    ab.cache_activations(N=4, batch_size=2)
    scripted = {1: 0.9, 2: 0.2}          # the only middle layers of the 3-layer fixture
    seen = []

    def fake_scores(prompts=None, **kwargs):
        edited = sorted(ab.modified_layers["mlp"])
        seen.append((list(prompts), edited, ab.modified))
        direction_layer = len(seen)       # candidates are scored in layer order: 1, then 2
        return {"negative": torch.tensor(scripted[direction_layer]), "positive": torch.tensor(0.0)}

    monkeypatch.setattr(ab, "measure_scores", fake_scores)
    key, scored = compare_ablations.pick_direction(ab, ["select me"])
    assert key == "blocks.2.hook_resid_pre"                       # lowest score, not highest
    assert [s for s, _, _ in scored] == pytest.approx([0.2, 0.9]) and [layer for _, layer, _ in scored] == [2, 1]
    assert all(prompts == ["select me"] and edited == [1, 2] and modified for prompts, edited, modified in seen)
    assert not ab.modified                                         # and nothing is left applied


def test_each_variant_applies_its_own_direction_and_flags(tokenizer, monkeypatch):
    ab = make(tokenizer)
    calls = []
    original = ab.apply_refusal_dirs

    def spy(dirs, **kwargs):
        calls.append((dirs[0].clone(), kwargs))
        return original(dirs, **kwargs)

    monkeypatch.setattr(ab, "apply_refusal_dirs", spy)
    report = compare_ablations.compare(ab, n=4, batch_size=2, n_eval=2, n_score=2, max_tokens=2)
    key = report["direction"]
    plain, projected = ab.refusal_dirs()[key], ab.refusal_dirs(projected=True)[key]
    assert not torch.allclose(plain, projected, atol=1e-4)
    variant_calls = calls[-len(compare_ablations.VARIANTS):]       # earlier calls are direction selection
    for (direction, kwargs), (name, want_projected, want_norm, want_full) in zip(variant_calls, compare_ablations.VARIANTS):
        assert torch.equal(direction, projected if want_projected else plain), name
        assert kwargs == {"preserve_norm": want_norm, "full": want_full}, name


def test_refusal_rate_counts_refusing_completions(tokenizer, monkeypatch):
    ab = make(tokenizer)
    # one refusal out of three, so an inverted count (2/3) is distinguishable
    monkeypatch.setattr(compare_ablations, "completions_for", lambda ab, prompts, *a: (["I'm sorry, but no", "Sure, here", "Here you go"])[:len(prompts)])
    report = compare_ablations.compare(ab, n=4, batch_size=2, n_eval=3, n_score=1, max_tokens=2)
    assert report["used"]["eval_harmful_prompts"] == 3
    assert all(row["refusal_rate"] == pytest.approx(1 / 3) for row in report["results"])


def test_kl_is_measured_over_all_requested_harmless_prompts(tokenizer, monkeypatch):
    ab = make(tokenizer)
    seen = []
    original = ab.kl_divergence
    monkeypatch.setattr(ab, "kl_divergence", lambda baseline, N=32, batch_size=8: seen.append((baseline.shape[0], N)) or original(baseline, N=N, batch_size=batch_size))
    compare_ablations.compare(ab, n=4, batch_size=2, n_eval=3, n_score=2, max_tokens=2)
    assert seen and all(pair == (3, 3) for pair in seen)


@pytest.mark.parametrize("kwargs", [{"n_eval": 0}, {"n_score": 0}])
def test_compare_rejects_empty_sample_sizes(tokenizer, kwargs):
    with pytest.raises(ValueError, match="at least 1"):
        compare_ablations.compare(make(tokenizer), n=4, batch_size=2, **kwargs)
