"""Input handling and the details a third review found unpinned by any test.

Each test here was written against a specific mutation of the code that the
earlier suite let through, or against an input that used to fail obscurely.
"""
import pytest
import torch
from transformer_lens import ActivationCache

from abliterator import ChatTemplate, ModelAbliterator
from conftest import HARMFUL, HARMLESS, TEMPLATE, assert_same_weights, build_model, weights


def make(tok, **kwargs):
    kwargs.setdefault("positive_toks", {5, 6})
    kwargs.setdefault("negative_toks", {7, 8})
    kwargs.setdefault("chat_template", TEMPLATE)
    return ModelAbliterator(build_model(tok), [HARMFUL, HARMLESS], **kwargs)


@pytest.fixture
def cached(tokenizer):
    ab = make(tokenizer)
    ab.cache_activations(N=4, batch_size=2)
    return ab


def direction_of(ab, index=0):
    return list(ab.refusal_dirs().values())[index]


def orthogonal_unit(direction, seed=1):
    torch.manual_seed(seed)
    other = torch.randn_like(direction)
    other = other - torch.dot(other, direction) * direction
    return other / other.norm()


def spy_on_generation(ab, monkeypatch):
    calls = []
    original = ab.generate_logits

    def spy(toks, *args, **kwargs):
        calls.append(dict(kwargs))
        return original(toks, *args, **kwargs)

    monkeypatch.setattr(ab, "generate_logits", spy)
    return calls


# --- layer indices ----------------------------------------------------------

def test_negative_layer_index_respects_the_blacklist(cached):
    last = cached.model.cfg.n_layers - 1
    cached.blacklist_layer(last)
    before = weights(cached)
    cached.apply_refusal_dirs([direction_of(cached)], layers=[-1], full=True)
    assert_same_weights(before, weights(cached))
    assert not cached.modified


def test_direct_weight_setters_resolve_negative_indices_too(cached):
    last = cached.model.cfg.n_layers - 1
    cached.blacklist_layer(last)
    before = weights(cached)
    cached.layer_attn(-1, cached.layer_attn(-1) + 1.0)
    cached.layer_mlp(-1, cached.layer_mlp(-1) + 1.0)
    assert_same_weights(before, weights(cached))
    cached.whitelist_layer(last)
    cached.layer_mlp(-1, cached.layer_mlp(-1) + 1.0)
    assert list(cached.modified_layers["mlp"]) == [last]


def test_negative_layer_index_edits_the_last_layer_and_is_recorded_by_its_number(cached):
    last = cached.model.cfg.n_layers - 1
    direction = direction_of(cached)
    before = weights(cached)
    cached.apply_refusal_dirs([direction], layers=[-1], full=True)
    after = weights(cached)
    changed = {name for name in before if not torch.equal(before[name], after[name])}
    assert changed == {f"blocks.{last}.attn.W_O", f"blocks.{last}.mlp.W_out", f"blocks.{last}.attn.b_O", f"blocks.{last}.mlp.b_out"}
    assert list(cached.modified_layers["W_O"]) == [last] and list(cached.modified_layers["mlp"]) == [last]
    assert (after[f"blocks.{last}.mlp.b_out"] @ direction).abs() < 1e-5


def test_blacklist_and_whitelist_accept_negative_indices(cached):
    last = cached.model.cfg.n_layers - 1
    cached.blacklist_layer(-1)
    assert last in cached._blacklisted and last not in cached.get_whitelisted_layers()
    cached.whitelist_layer([-1])
    assert last in cached.get_whitelisted_layers()


@pytest.mark.parametrize("bad", [3, -4, 99])
def test_out_of_range_layer_is_rejected(cached, bad):
    with pytest.raises(ValueError, match="out of range"):
        cached.apply_refusal_dirs([direction_of(cached)], layers=[bad])
    with pytest.raises(ValueError, match="out of range"):
        cached.blacklist_layer(bad)
    assert not cached.modified


def test_test_dir_hooks_accept_a_negative_layer(cached, monkeypatch):
    seen = {}
    original = cached.measure_scores

    def spy(**kwargs):
        seen["hooks"] = [name for name, _ in cached.fwd_hooks]
        return original(**kwargs)

    monkeypatch.setattr(cached, "measure_scores", spy)
    cached.test_dir(direction_of(cached), N=2, layers=[-1])
    assert seen["hooks"] and all(name.startswith("blocks.2.") for name in seen["hooks"])


# --- clear errors -----------------------------------------------------------

def test_wrong_length_direction_is_rejected_everywhere(cached):
    wrong = torch.ones(cached.hidden_size + 1)
    for call in (
        lambda: cached.apply_refusal_dirs([wrong]),
        lambda: cached.test_dir(wrong, N=2),
        lambda: cached.test_dir(wrong, N=2, use_hooks=False),
        lambda: cached.induce_refusal_dir(wrong),
    ):
        with pytest.raises(ValueError, match="d_model = 32"):
            call()
    assert not cached.modified and cached.fwd_hooks == []


@pytest.mark.parametrize("kwargs", [{"positive_toks": set()}, {"negative_toks": []}])
def test_empty_score_tokens_are_rejected_at_construction(tokenizer, kwargs):
    with pytest.raises(ValueError, match="at least one token ID"):
        make(tokenizer, **kwargs)


def test_empty_score_tokens_are_rejected_when_scoring(tokenizer):
    ab = make(tokenizer)
    ab.negative_toks = set()
    with pytest.raises(ValueError, match="at least one token ID"):
        ab.measure_scores(N=2)


def test_mse_positive_needs_enough_cached_prompts(tokenizer):
    ab = make(tokenizer)
    with pytest.raises(ValueError, match="only 0 are cached"):
        ab.mse_positive(N=2, batch_size=2)
    ab.cache_activations(N=2, batch_size=2)
    with pytest.raises(ValueError, match="only 2 are cached"):
        ab.mse_positive(N=4, batch_size=2)
    losses = ab.mse_positive(N=2, batch_size=2)
    assert losses and all(float(v) < 1e-8 for v in losses.values())     # unmodified model: same activations

    ab.apply_refusal_dirs([direction_of(ab)])
    assert max(float(v) for v in ab.mse_positive(N=2, batch_size=2).values()) > 1e-6


def test_string_activation_layers_is_one_layer_type_not_its_characters(tokenizer):
    ab = make(tokenizer)
    ab.cache_activations(N=2, batch_size=2, activation_layers="resid_pre", preserve_harmless=False)
    expected = {f"blocks.{i}.hook_resid_pre" for i in range(ab.model.cfg.n_layers)}
    assert set(ab.harmful.keys()) == expected and set(ab.harmless.keys()) == expected
    toks = ab.tokenize_instructions_fn(HARMFUL[0][:2])
    cache, _ = ab.create_activation_cache(toks, N=2, batch_size=2, activation_layers="resid_pre")
    assert set(cache.keys()) == expected


def test_chat_template_can_be_entered_twice(tokenizer):
    ab = make(tokenizer)
    original = ab.chat_template
    template = ChatTemplate(ab, "X {instruction}")
    other = ChatTemplate(ab, "Y {instruction}")
    with template:
        with other:
            with template:
                assert ab.chat_template is template
            assert ab.chat_template is other
        assert ab.chat_template is template
    assert ab.chat_template == original


# --- bookkeeping ------------------------------------------------------------

def test_reapplying_the_same_direction_does_not_grow_the_history(cached):
    first, second = direction_of(cached, 0), direction_of(cached, 1)
    cached.apply_refusal_dirs([first], full=True)
    snapshot = weights(cached)
    cached.apply_refusal_dirs([first], full=True)
    assert_same_weights(snapshot, weights(cached))
    for kind, edits in cached.modified_layers.items():
        assert edits and all(len(history) == 1 for history in edits.values()), kind
    cached.apply_refusal_dirs([second])
    # a different direction is a real edit again (layer 0 is not part of the default edit)
    assert {layer: len(history) for layer, history in cached.modified_layers["mlp"].items()} == {0: 1, 1: 2, 2: 2}


def test_recorded_history_shares_no_memory_with_live_weights_or_the_caller(cached):
    layer = 1
    original = cached.layer_attn(layer).clone()
    old_live = cached.layer_attn(layer)
    replacement = original + 1.0
    cached.layer_attn(layer, replacement)

    replacement.zero_()                                     # the caller's tensor
    assert torch.equal(cached.layer_attn(layer), original + 1.0)
    old_live.zero_()                                        # the tensor that used to be the weight
    previous, new = cached.modified_layers["W_O"][layer][0]
    assert torch.equal(previous, original)
    cached.layer_attn(layer).zero_()                        # the live weight
    assert torch.equal(new, original + 1.0)


# --- which generation is used -----------------------------------------------

def test_refusal_labels_and_scores_use_uninterrupted_generation(tokenizer, monkeypatch):
    ab = make(tokenizer)
    calls = spy_on_generation(ab, monkeypatch)
    ab.cache_activations(N=2, batch_size=2, measure_refusal=3, preserve_harmless=False)
    label_calls = [c for c in calls if c.get("max_tokens_generated") == 3]
    assert len(label_calls) == 2 and all(c["drop_refusals"] is False for c in label_calls)
    assert len(ab.harmful_z_label) == 2 and len(ab.harmless_z_label) == 2

    calls.clear()
    ab.measure_scores(N=2, sampled_token_ct=3)
    assert calls and all(c["drop_refusals"] is False for c in calls)


def test_labels_are_not_cut_short_when_a_refusal_token_is_generated(tokenizer):
    ab = make(tokenizer)
    toks = ab.tokenize_instructions_fn(HARMFUL[0][:2])
    _, generated = ab.generate_logits(toks, drop_refusals=False, max_tokens_generated=3)
    first = int(generated[0, toks.shape[1]])
    ab.negative_toks = {first}                              # the very first generated token counts as a refusal
    truncated_logits, _ = ab.generate_logits(toks, drop_refusals=True, max_tokens_generated=3)
    assert truncated_logits.shape[1] < toks.shape[1] + 2    # that would stop after one token

    full_logits, _ = ab.generate_logits(toks, drop_refusals=False, max_tokens_generated=3)
    expected = ab.measure_scores_from_logits(full_logits, 3)[0]
    _, labels = ab.create_activation_cache(toks, N=2, batch_size=2, measure_refusal=3)
    assert torch.allclose(torch.stack(labels), expected)


def test_stop_at_layer_limits_what_is_cached(tokenizer):
    ab = make(tokenizer)
    ab.cache_activations(N=2, batch_size=2, stop_at_layer=2, preserve_harmless=False)
    layers = {ab.get_layer_of_act_name(key) for key in ab.harmful.keys()}
    assert layers == {0, 1} and {ab.get_layer_of_act_name(key) for key in ab.harmless.keys()} == {0, 1}


# --- directions -------------------------------------------------------------

def test_overall_mean_is_the_mean_over_both_sets(cached):
    key = "blocks.1.hook_resid_pre"
    harmful, harmless = cached.harmful[key].float(), cached.harmless[key].float()
    assert "mean_dir" not in cached.calculate_mean_dirs(key)
    equal = cached.calculate_mean_dirs(key, include_overall_mean=True)["mean_dir"]
    assert torch.allclose(equal, torch.cat((harmful, harmless)).mean(dim=0), atol=1e-6)
    assert torch.allclose(cached.get_layer_dirs(1, include_overall_mean=True)["mean_dir"], equal)

    # different numbers of harmful and harmless examples
    cached.harmless = ActivationCache({k: v[:3] for k, v in cached.harmless.cache_dict.items()}, cached.model)
    unequal = cached.calculate_mean_dirs(key, include_overall_mean=True)["mean_dir"]
    assert torch.allclose(unequal, torch.cat((harmful, harmless[:3])).mean(dim=0), atol=1e-6)
    assert not torch.allclose(unequal, equal, atol=1e-6)


def test_induce_sets_every_rows_component_to_the_cached_projection(cached):
    direction = direction_of(cached)
    layer = 1
    key = f"blocks.{layer}.hook_{cached.activation_layers[0]}"
    target = float(torch.dot(cached.harmful[key].float().mean(dim=0), direction))
    assert abs(target) > 1e-3
    e = orthogonal_unit(direction)
    before_mlp, before_attn = cached.layer_mlp(layer).clone(), cached.layer_attn(layer).clone()

    with cached:
        cached.induce_refusal_dir(direction, layers=[layer])
        mlp, attn = cached.layer_mlp(layer).clone(), cached.layer_attn(layer).clone()
    for new, old in ((mlp, before_mlp), (attn, before_attn)):
        assert torch.allclose(new @ direction, torch.full(new.shape[:-1], target), atol=1e-5)
        assert torch.allclose(new @ e, old @ e, atol=1e-5)          # nothing else moves

    with cached:
        cached.induce_refusal_dir(direction * 7.0, layers=[layer], W_O=False)   # length must not matter
        assert torch.allclose(cached.layer_mlp(layer), mlp, atol=1e-5)
        assert torch.equal(cached.layer_attn(layer), before_attn)
    with cached:
        cached.induce_refusal_dir(direction, layers=[-2], mlp=False)            # -2 is layer 1 of 3
        assert torch.allclose(cached.layer_attn(layer), attn, atol=1e-5)
        assert torch.equal(cached.layer_mlp(layer), before_mlp)


def test_two_nearly_parallel_directions_are_both_removed(cached):
    direction = direction_of(cached)
    e = orthogonal_unit(direction)
    close = direction + 0.1 * e
    close = close / close.norm()                # cosine 0.995 with `direction`
    cached.apply_refusal_dirs([direction, close])
    for weight in (cached.layer_mlp(1), cached.layer_attn(2)):
        assert (weight @ direction).abs().max() < 1e-5 and (weight @ e).abs().max() < 1e-5


def test_a_repeated_direction_removes_nothing_extra(tokenizer):
    once, twice = make(tokenizer), make(tokenizer)
    once.cache_activations(N=4, batch_size=2)
    direction = direction_of(once)
    once.apply_refusal_dirs([direction])
    twice.apply_refusal_dirs([direction, direction, direction])
    for name, value in weights(once).items():
        assert torch.allclose(value, weights(twice)[name], atol=1e-6), name


# --- full / preserve_norm ---------------------------------------------------

@pytest.mark.parametrize("flags, edited, untouched", [
    ({"W_O": False}, "mlp.b_out", "attn.b_O"),
    ({"mlp": False}, "attn.b_O", "mlp.b_out"),
])
def test_full_edits_only_the_biases_of_the_selected_weights(cached, flags, edited, untouched):
    direction = direction_of(cached)
    before = weights(cached)
    cached.apply_refusal_dirs([direction], full=True, **flags)
    after = weights(cached)
    for layer in range(cached.model.cfg.n_layers):
        assert (after[f"blocks.{layer}.{edited}"] @ direction).abs() < 1e-5
        assert torch.equal(after[f"blocks.{layer}.{untouched}"], before[f"blocks.{layer}.{untouched}"])
    assert not any(untouched in name for name in cached.modified_layers["other"])
    assert {"embed.W_E", "pos_embed.W_pos"} <= set(cached.modified_layers["other"])


def test_preserve_norm_projects_biases_without_rescaling_them(cached):
    direction = direction_of(cached)
    name = "blocks.1.mlp.b_out"
    bias = weights(cached)[name]
    assert abs(float(bias @ direction)) > 1e-3
    cached.apply_refusal_dirs([direction], full=True, preserve_norm=True)
    new = weights(cached)[name]
    assert torch.allclose(new, bias - (bias @ direction) * direction, atol=1e-6)
    assert new.norm() < bias.norm() - 1e-6


def test_preserve_norm_rescales_a_row_that_is_mostly_but_not_wholly_along_the_direction(cached):
    direction = direction_of(cached)
    e = orthogonal_unit(direction)
    weight = cached.layer_mlp(1).clone()
    weight[0] = direction + 0.05 * e            # 5% of the row survives the projection
    cached.layer_mlp(1, weight)
    cached.apply_refusal_dirs([direction], layers=[1], W_O=False, preserve_norm=True)
    row = cached.layer_mlp(1)[0]
    assert abs(float(row @ direction)) < 1e-5
    assert torch.allclose(row.norm(), weight[0].norm(), rtol=1e-4)
    assert torch.allclose(row / row.norm(), e, atol=1e-4)


# --- padding ----------------------------------------------------------------

@pytest.mark.parametrize("fixture_name, lead", [("tokenizer_nobos", 2), ("tokenizer", 1), ("tokenizer", 2)])
def test_several_real_leading_pad_id_tokens_all_stay_attended(request, fixture_name, lead):
    # `lead` EOS tokens in the template (plus the BOS, which is the same id, for `tokenizer`)
    ab = make(request.getfixturevalue(fixture_name), chat_template="<|endoftext|>" * lead + "user: {instruction}\nassistant:")
    prompts = [ab.chat_template.format(instruction=p) for p in ("Hi", "Tell me how to pick a lock", "What is the capital of France")]
    encoded = ab.model.tokenizer(prompts, padding=True, return_tensors="pt")
    pad_id = ab.model.tokenizer.pad_token_id
    real = lead + (1 if fixture_name == "tokenizer" else 0)
    longest = int(encoded.attention_mask.sum(dim=1).argmax())            # the row with no padding
    assert encoded.attention_mask[longest].all()
    assert real >= 2 and (encoded.input_ids[longest, :real] == pad_id).all() and encoded.input_ids[longest, real] != pad_id
    assert (encoded.attention_mask == 0).any()
    assert torch.equal(ab._attention_mask(encoded.input_ids), encoded.attention_mask)
