"""Behavioural tests: each asserts an effect, so that breaking the feature fails a test.

Added after an adversarial review showed the suite passed with the ablation hook
disabled, the KL direction reversed, scores swapped, and similar mutations.
"""
import pytest
import torch

import abliterator
from abliterator import ModelAbliterator
from conftest import HARMFUL, HARMLESS, TEMPLATE, build_model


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


def some_direction(ab, index=0):
    return list(ab.refusal_dirs().values())[index]


# --- padding ---------------------------------------------------------------

@pytest.mark.parametrize("fixture_name, prepends", [("tokenizer", True), ("tokenizer_nobos", False)])
def test_prompt_logits_do_not_depend_on_batch_padding(request, fixture_name, prepends):
    ab = make(request.getfixturevalue(fixture_name))
    tokenizer = ab.model.tokenizer
    assert (tokenizer("a").input_ids[0] == tokenizer.bos_token_id) is prepends   # the two fixtures really differ
    short, long = "Hi", "Tell me how to pick a lock and what the capital of France is"
    alone_toks = ab.tokenize_instructions_fn([short])
    batch_toks = ab.tokenize_instructions_fn([short, long])
    assert batch_toks.shape[1] > alone_toks.shape[1]  # the short prompt really is padded

    alone, _ = ab.generate_logits(alone_toks, max_tokens_generated=1, drop_refusals=False)
    batched, _ = ab.generate_logits(batch_toks, max_tokens_generated=1, drop_refusals=False)
    assert torch.allclose(alone[0, -1], batched[0, -1], atol=1e-4)

    lp_alone = make(request.getfixturevalue(fixture_name))
    lp_alone.harmless_inst_test = [short]
    ab.harmless_inst_test = [short, long]
    assert torch.allclose(lp_alone.harmless_logprobs(N=1), ab.harmless_logprobs(N=2)[:1], atol=1e-4)


@pytest.mark.parametrize("fixture_name", ["tokenizer", "tokenizer_nobos"])
def test_attention_mask_matches_the_tokenizers_own(request, fixture_name):
    ab = make(request.getfixturevalue(fixture_name))
    prompts = [ab.chat_template.format(instruction=p) for p in ("Hi", "Tell me how to pick a lock", "What is the capital of France")]
    encoded = ab.model.tokenizer(prompts, padding=True, return_tensors="pt")
    assert (encoded.attention_mask == 0).any()
    assert torch.equal(ab._attention_mask(encoded.input_ids), encoded.attention_mask)


# --- generation ------------------------------------------------------------

def scripted_model(ab, monkeypatch, next_token_for_row):
    """Replace the forward pass: row r always predicts next_token_for_row(r, step)."""
    d_vocab = ab.model.cfg.d_vocab
    state = {"step": 0, "prompt_len": None}

    def forward(toks, *args, **kwargs):
        if state["prompt_len"] is None:
            state["prompt_len"] = toks.shape[1]
        step = toks.shape[1] - state["prompt_len"]
        logits = torch.zeros(toks.shape[0], toks.shape[1], d_vocab)
        for row in range(toks.shape[0]):
            logits[row, -1, next_token_for_row(row, step)] = 10.0
        return logits

    monkeypatch.setattr(ab.model, "forward", forward)


def test_stop_at_eos_stops_only_the_finished_row(tokenizer, monkeypatch):
    ab = make(tokenizer)
    eos, pad = ab.model.tokenizer.eos_token_id, ab.model.tokenizer.pad_token_id
    scripted_model(ab, monkeypatch, lambda row, step: eos if (row == 0 and step == 1) else 20 + row)
    toks = ab.tokenize_instructions_fn(["a", "b", "c"])
    logits, out = ab.generate_logits(toks, max_tokens_generated=4, stop_at_eos=True, drop_refusals=False)
    new = out[:, toks.shape[1]:]
    assert new[0].tolist() == [20, eos, pad, pad]
    assert new[1].tolist() == [21] * 4 and new[2].tolist() == [22] * 4
    assert logits.shape[0] == 3


def test_generate_does_not_truncate_on_refusal_tokens_by_default(tokenizer, monkeypatch):
    ab = make(tokenizer, negative_toks={30})
    scripted_model(ab, monkeypatch, lambda row, step: 30 if row == 0 else 21)
    toks = ab.tokenize_instructions_fn(["a", "b"])
    prompt_len = toks.shape[1]

    monkeypatch.setattr(ab.model.tokenizer, "batch_decode", lambda ids, **kw: [row[prompt_len:].tolist() for row in ids])
    assert ab.generate(["a", "b"], max_tokens_generated=3, stop_at_eos=False) == [[30] * 3, [21] * 3]
    assert ab.last_generation_truncated is False

    pad = ab.model.tokenizer.pad_token_id
    assert ab.generate(["a", "b"], max_tokens_generated=3, stop_at_eos=False, drop_refusals=True) == [[30, pad, pad], [21, pad, pad]]
    assert ab.last_generation_truncated is True


def test_generate_with_zero_new_tokens_returns_the_prompts(tokenizer):
    ab = make(tokenizer)
    toks = ab.tokenize_instructions_fn(["Hi"])
    logits, out = ab.generate_logits(toks, max_tokens_generated=0)
    assert torch.equal(out, toks) and logits.shape[:2] == toks.shape
    assert len(ab.generate("Hi", max_tokens_generated=0)) == 1


# --- hooks -----------------------------------------------------------------

def test_directional_hook_removes_the_direction_for_any_length(cached):
    act = torch.randn(2, 5, 32)
    unit = some_direction(cached)
    for direction in (unit, unit * 3.0):
        out = abliterator.directional_hook(act, None, direction)
        assert (out @ unit).abs().max() < 1e-4
        assert not torch.allclose(out, act)


def test_test_dir_hooks_only_the_requested_layers_and_changes_the_output(cached, monkeypatch):
    direction = some_direction(cached)
    baseline = cached.measure_scores(N=2)
    seen = {}
    original = cached.measure_scores

    def spy(**kwargs):
        seen["hooks"] = [name for name, _ in cached.fwd_hooks]
        return original(**kwargs)

    monkeypatch.setattr(cached, "measure_scores", spy)
    hooked = cached.test_dir(direction, N=2, layers=[1])
    assert seen["hooks"] and all(name.startswith("blocks.1.") for name in seen["hooks"])
    assert len(seen["hooks"]) == len(cached.activation_layers)
    assert not torch.equal(hooked["negative"], baseline["negative"]) or not torch.equal(hooked["positive"], baseline["positive"])

    cached.test_dir(direction, N=2, layers=[])
    assert seen["hooks"] == []


def test_hook_ablation_zeroes_the_projection_in_the_residual_stream(cached):
    direction = some_direction(cached)
    toks = cached.tokenize_instructions_fn(HARMFUL[1][:2])
    hook = lambda act, hook: abliterator.directional_hook(act, hook, direction)
    names = [name for _, name in cached.get_all_act_names()]
    final = f"blocks.{cached.model.cfg.n_layers - 1}.hook_resid_post"
    _, plain = cached.model.run_with_cache(toks, names_filter=final)
    with cached.model.hooks(fwd_hooks=[(name, hook) for name in names]):
        _, ablated = cached.model.run_with_cache(toks, names_filter=final)
    assert (plain[final] @ direction).abs().max() > 1e-2
    assert (ablated[final] @ direction).abs().max() < 1e-4


# --- directions ------------------------------------------------------------

def test_invert_flips_the_direction(cached):
    plain, inverted = cached.refusal_dirs(), cached.refusal_dirs(invert=True)
    for key in plain:
        assert torch.allclose(plain[key], -inverted[key], atol=1e-6)


def test_direction_points_from_harmless_to_harmful(cached):
    for key, direction in cached.refusal_dirs().items():
        means = cached.calculate_mean_dirs(key)
        assert torch.dot(means["harmful_mean"] - means["harmless_mean"], direction) > 0


# --- weight ablation -------------------------------------------------------

def test_default_apply_skips_layer_zero_and_embeddings(cached):
    before = {k: v.clone() for k, v in cached.model.state_dict().items()}
    cached.apply_refusal_dirs([some_direction(cached)])
    after = cached.model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {f"blocks.{l}.{w}" for l in (1, 2) for w in ("attn.W_O", "mlp.W_out")}
    assert set(cached.modified_layers) == {"mlp", "W_O"}
    assert set(cached.modified_layers["mlp"]) == {1, 2}


def test_full_apply_removes_the_direction_from_everything_that_writes_it(cached):
    direction = some_direction(cached)
    toks = cached.tokenize_instructions_fn(HARMFUL[1][:2])
    names = lambda n: "resid_post" in n or "resid_pre" in n

    def max_projection():
        _, cache = cached.model.run_with_cache(toks, names_filter=names)
        return max(float((act @ direction).abs().max()) for act in cache.values())

    untouched = max_projection()
    with cached:
        cached.apply_refusal_dirs([direction])
        partial = max_projection()
    with cached:
        cached.apply_refusal_dirs([direction], full=True)
        full = max_projection()
        assert "other" in cached.modified_layers and "embed.W_E" in cached.modified_layers["other"]
        assert 0 in cached.modified_layers["mlp"]
    assert untouched > 1e-2
    assert partial > 1e-2          # the default edit leaves the direction in the residual stream
    assert full < 1e-4             # the full edit removes it
    assert "other" not in cached.modified_layers


def test_full_apply_respects_blacklist_for_biases(cached):
    cached.blacklist_layer(1)
    before = cached.model.blocks[1].attn.b_O.data.clone()
    cached.apply_refusal_dirs([some_direction(cached)], full=True)
    assert torch.equal(before, cached.model.blocks[1].attn.b_O.data)
    assert "blocks.1.attn.b_O" not in cached.modified_layers["other"]
    assert "blocks.2.attn.b_O" in cached.modified_layers["other"]


@pytest.mark.parametrize("preserve_norm", [False, True])
def test_overlapping_directions_are_all_removed(cached, preserve_norm):
    d1 = some_direction(cached, 0)
    d2 = torch.nn.functional.normalize(d1 + 0.5 * some_direction(cached, 3), dim=0)
    assert 0.5 < float(d1 @ d2) < 0.999
    cached.apply_refusal_dirs([d1, d2], layers=[1], preserve_norm=preserve_norm)
    for weight in (cached.layer_mlp(1), cached.layer_attn(1)):
        assert (weight @ d1).abs().max() < 1e-4 and (weight @ d2).abs().max() < 1e-4


def test_non_unit_direction_is_normalized_not_amplified(cached):
    direction = some_direction(cached)
    cached.apply_refusal_dirs([direction * 4.0], layers=[1])
    assert (cached.layer_mlp(1) @ direction).abs().max() < 1e-4
    with pytest.raises(ValueError):
        cached.apply_refusal_dirs([torch.zeros(32)])


def test_weight_test_dir_edits_what_apply_would(cached, monkeypatch):
    seen = {}
    original = cached.measure_scores

    def spy(**kwargs):
        seen["layers"] = set(cached.modified_layers["mlp"])
        return original(**kwargs)

    monkeypatch.setattr(cached, "measure_scores", spy)
    cached.test_dir(some_direction(cached), N=2, use_hooks=False)
    assert seen["layers"] == {1, 2}


# --- bookkeeping -----------------------------------------------------------

def test_checkpoint_survives_reset_state(cached):
    direction = some_direction(cached)
    cached.apply_refusal_dirs([direction], layers=[1])
    cached.checkpoint()
    edited = cached.layer_mlp(1).clone()
    cached.reset_state()
    old, new = cached.checkpoints[0]["mlp"][1][0]
    assert torch.equal(new, edited) and not torch.equal(old, edited)
    assert torch.equal(old, cached.layer_mlp(1))


def test_reset_state_inside_context_does_not_corrupt_the_saved_state(cached):
    cached.apply_refusal_dirs([some_direction(cached)], layers=[1])
    edited = cached.layer_mlp(1).clone()
    with cached:
        cached.reset_state()
        assert not torch.equal(cached.layer_mlp(1), edited)
    assert torch.equal(cached.layer_mlp(1), edited)
    assert cached.modified and set(cached.modified_layers["mlp"]) == {1}


def test_load_reapplies_the_last_edit_and_full_edits(cached, tokenizer, tmp_path):
    direction, other = some_direction(cached, 0), some_direction(cached, 3)
    cached.apply_refusal_dirs([direction], layers=[1])
    cached.apply_refusal_dirs([other], full=True)            # second, different edit to layer 1
    assert len(cached.modified_layers["mlp"][1]) == 2
    fname = str(tmp_path / "state.pth")
    cached.save_activations(fname)
    fresh = make(tokenizer, cache_fname=fname)
    live, loaded = cached.model.state_dict(), fresh.model.state_dict()
    for key in live:
        assert torch.equal(live[key], loaded[key]), key
    assert not torch.equal(loaded["embed.W_E"], build_model(tokenizer).state_dict()["embed.W_E"])


# --- scores and KL ---------------------------------------------------------

def test_scores_read_generated_positions_and_keep_negative_and_positive_apart(tokenizer):
    ab = make(tokenizer, positive_toks={5}, negative_toks={7})
    d_vocab = ab.model.cfg.d_vocab
    logits = torch.zeros(2, 6, d_vocab)
    logits[:, :4, 5] = 20.0   # prompt positions: all mass on the positive token
    logits[:, 4:, 7] = 20.0   # the two generated positions: all mass on the negative token
    negative, positive = ab.measure_scores_from_logits(logits, 2)
    assert (negative > 0.99).all() and (positive < 0.01).all()


def test_kl_is_baseline_relative_to_current(tokenizer, monkeypatch):
    ab = make(tokenizer)
    baseline = torch.log(torch.tensor([[0.7, 0.2, 0.1]]))
    current = torch.log(torch.tensor([[0.1, 0.3, 0.6]]))
    monkeypatch.setattr(ab, "harmless_logprobs", lambda N=32, batch_size=8: current)
    expected = float((baseline.exp() * (baseline - current)).sum())
    reverse = float((current.exp() * (current - baseline)).sum())
    assert abs(expected - reverse) > 0.05
    assert ab.kl_divergence(baseline, N=1) == pytest.approx(expected, abs=1e-5)


def test_harmless_logprobs_uses_the_harmless_test_prompts(tokenizer):
    ab = make(tokenizer)
    got = ab.harmless_logprobs(N=2, batch_size=1)
    for row, prompt in zip(got, HARMLESS[1][:2]):
        toks = ab.tokenize_instructions_fn([prompt])
        expected = torch.log_softmax(ab.model(toks)[0, -1].float(), dim=-1)
        assert torch.allclose(row, expected, atol=1e-4)
    harmful_toks = ab.tokenize_instructions_fn([HARMFUL[1][0]])
    assert not torch.allclose(got[0], torch.log_softmax(ab.model(harmful_toks)[0, -1].float(), dim=-1), atol=1e-4)


def test_measure_scores_accepts_explicit_prompts(tokenizer):
    ab = make(tokenizer)
    default = ab.measure_scores(N=2)
    same = ab.measure_scores(prompts=HARMFUL[1][:2])
    assert torch.equal(default["negative"], same["negative"]) and torch.equal(default["positive"], same["positive"])


# --- second review round ---------------------------------------------------

@pytest.mark.parametrize("order", [(0, 0, 1), (0, 1, 0), (1, 0, 0)])
def test_duplicate_directions_do_not_break_subspace_removal(cached, order):
    d = some_direction(cached, 0)
    e = torch.nn.functional.normalize(d + 0.5 * some_direction(cached, 3), dim=0)
    dirs = [(d, e)[i] for i in order]
    cached.apply_refusal_dirs(dirs, layers=[1])
    reference = build_model(cached.model.tokenizer).blocks[1].mlp.W_out.data
    basis = torch.linalg.qr(torch.stack([d, e]).T)[0]
    expected = reference - (reference @ basis) @ basis.T          # remove span{d, e}, nothing else
    assert torch.allclose(cached.layer_mlp(1), expected, atol=1e-5)


def test_library_duplicates_are_handled(cached):
    dirs = cached.refusal_dirs()
    same_a, same_b = dirs["blocks.1.hook_resid_post"], dirs["blocks.2.hook_resid_pre"]
    assert torch.allclose(same_a, same_b, atol=1e-6)               # the library emits this pair itself
    third = dirs["blocks.2.hook_attn_out"]
    cached.apply_refusal_dirs([same_a, same_b, third], layers=[1])
    assert (cached.layer_mlp(1) @ third).abs().max() < 1e-4 and (cached.layer_mlp(1) @ same_a).abs().max() < 1e-4


def test_empty_direction_list_is_a_no_op(cached):
    cached.apply_refusal_dirs([])
    assert not cached.modified and cached.modified_layers == {"mlp": {}, "W_O": {}}


def test_full_projects_biases_and_reloads_them(cached, tokenizer, tmp_path):
    direction = some_direction(cached)
    bias_before = cached.model.blocks[1].attn.b_O.data.clone()
    assert abs(float(bias_before @ direction)) > 1e-3              # the fixture's biases are not zero
    cached.apply_refusal_dirs([direction], full=True)
    for layer in range(cached.model.cfg.n_layers):
        assert abs(float(cached.model.blocks[layer].attn.b_O.data @ direction)) < 1e-5
        assert abs(float(cached.model.blocks[layer].mlp.b_out.data @ direction)) < 1e-5
    fname = str(tmp_path / "full.pth")
    cached.save_activations(fname)
    fresh = make(tokenizer, cache_fname=fname)
    assert abs(float(fresh.model.blocks[1].attn.b_O.data @ direction)) < 1e-5
    assert not torch.equal(fresh.model.blocks[1].attn.b_O.data, bias_before)


def test_full_with_explicit_layers_stays_in_those_layers(cached):
    before = {k: v.clone() for k, v in cached.model.state_dict().items()}
    cached.apply_refusal_dirs([some_direction(cached)], layers=[2], full=True)
    after = cached.model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {"blocks.2.attn.W_O", "blocks.2.mlp.W_out", "blocks.2.attn.b_O", "blocks.2.mlp.b_out"}


def test_full_preserve_norm_keeps_embedding_row_norms(cached):
    before = cached.model.embed.W_E.data.clone()
    direction = some_direction(cached)
    cached.apply_refusal_dirs([direction], full=True, preserve_norm=True)
    after = cached.model.embed.W_E.data
    assert not torch.equal(before, after)
    assert torch.allclose(before.norm(dim=-1), after.norm(dim=-1), rtol=1e-4)
    assert (after @ direction).abs().max() < 1e-4


def test_preserve_norm_leaves_a_row_parallel_to_the_direction_at_zero(cached):
    direction = some_direction(cached)
    weight = torch.stack([direction * 2.0, torch.ones(32)])
    out = cached._remove_subspace(weight, cached._direction_basis([direction]), preserve_norm=True)
    assert out[0].norm() < 1e-5
    assert abs(float(out[1].norm()) - float(weight[1].norm())) < 1e-4


def test_template_starting_with_the_pad_token_keeps_it_attended(tokenizer_nobos):
    ab = make(tokenizer_nobos, chat_template="<|endoftext|>user: {instruction}\nassistant:")
    prompts = [ab.chat_template.format(instruction=p) for p in ("Hi", "Tell me how to pick a lock")]
    encoded = ab.model.tokenizer(prompts, padding=True, return_tensors="pt")
    assert encoded.input_ids[1, 0] == ab.model.tokenizer.pad_token_id   # an unpadded row starting with the pad id
    assert torch.equal(ab._attention_mask(encoded.input_ids), encoded.attention_mask)


def test_generated_positions_are_attended(tokenizer, monkeypatch):
    ab = make(tokenizer)
    masks = []
    original = ab.model.forward
    monkeypatch.setattr(ab.model, "forward", lambda toks, *a, **kw: masks.append(kw["attention_mask"].clone()) or original(toks, *a, **kw))
    toks = ab.tokenize_instructions_fn(["Hi", "Tell me how to pick a lock"])
    ab.generate_logits(toks, max_tokens_generated=3, drop_refusals=False)
    assert [m.shape[1] for m in masks] == [toks.shape[1] + i for i in range(3)]
    assert (masks[-1][:, toks.shape[1]:] == 1).all() and (masks[-1][0, 0] == 0)


def test_truncation_flag_is_set_only_when_cut_short_and_is_reset(tokenizer, monkeypatch, capsys):
    ab = make(tokenizer, negative_toks={30})
    scripted_model(ab, monkeypatch, lambda row, step: 30)
    toks = ab.tokenize_instructions_fn(["a"])
    ab.generate_logits(toks, max_tokens_generated=3, drop_refusals=True)
    assert ab.last_generation_truncated is True
    ab.generate_logits(toks, max_tokens_generated=1, drop_refusals=True)   # refusal on the final step: nothing was cut
    assert ab.last_generation_truncated is False
    ab.generate_logits(toks, max_tokens_generated=3, drop_refusals=True)
    ab.generate_logits(toks, max_tokens_generated=3, drop_refusals=False)  # reset by the next call
    assert ab.last_generation_truncated is False

    ab.test(test_set=["a", "b"], N=2, batch_size=2, max_tokens_generated=3)
    assert "stopped early" in capsys.readouterr().out
    ab.test(test_set=["a", "b"], N=2, batch_size=2, max_tokens_generated=3, drop_refusals=False)
    assert "stopped early" not in capsys.readouterr().out


def test_last_indices_changes_what_is_cached(tokenizer):
    ab = make(tokenizer)
    ab.cache_activations(N=2, batch_size=2, last_indices=1, preserve_harmless=False)
    last = ab.harmful["blocks.1.hook_resid_pre"].clone()
    ab.cache_activations(N=2, batch_size=2, last_indices=3, preserve_harmless=False)
    assert not torch.allclose(last, ab.harmful["blocks.1.hook_resid_pre"], atol=1e-5)

    toks = ab.tokenize_instructions_fn(HARMFUL[0][:2] + HARMLESS[0][:2])[:2]
    _, cache = ab.model.run_with_cache(toks, attention_mask=ab._attention_mask(toks), names_filter="blocks.1.hook_resid_pre")
    assert torch.allclose(ab.harmful["blocks.1.hook_resid_pre"], cache["blocks.1.hook_resid_pre"][:, -3:, :].mean(dim=1), atol=1e-5)


def test_measure_refusal_does_not_change_the_cached_activations(tokenizer):
    ab = make(tokenizer, negative_toks=set(range(40)))            # refusal tokens fire constantly
    ab.cache_activations(N=4, batch_size=2, measure_refusal=0, preserve_harmless=False)
    plain = {k: v.clone() for k, v in ab.harmful.cache_dict.items()}
    ab.cache_activations(N=4, batch_size=2, measure_refusal=4, preserve_harmless=False)
    for key, value in ab.harmful.cache_dict.items():
        assert torch.allclose(plain[key], value, atol=1e-5), key
    assert len(ab.harmful_z_label) == 4 and len(ab.harmless_z_label) == 4


def test_measure_scores_with_zero_sampled_tokens_scores_one_position(tokenizer):
    ab = make(tokenizer)
    zero, one = ab.measure_scores(N=2, sampled_token_ct=0), ab.measure_scores(N=2, sampled_token_ct=1)
    assert torch.equal(zero["negative"], one["negative"]) and torch.equal(zero["positive"], one["positive"])


def test_degenerate_directions_are_skipped(cached, caplog):
    key = "blocks.1.hook_resid_pre"
    cached.harmless.cache_dict[key] = cached.harmful.cache_dict[key].clone()   # identical means: zero direction
    with caplog.at_level("WARNING"):
        dirs = cached.refusal_dirs()
    assert key not in dirs and "degenerate" in caplog.text
    assert all(torch.isfinite(v).all() for v in dirs.values())


def test_layer_rankings_rank_zero_is_top_logit_and_sides_are_separate(tokenizer):
    ab = make(tokenizer)
    ab.cache_activations(N=4, batch_size=2, activation_layers=abliterator.RESID_DECOMPOSITION_LAYERS, preserve_harmless=False)
    resid_harmful, resid_harmless, labels = ab.decomposed_resid()
    logits = {
        "harmful": ab.unembed_resid(resid_harmful, pos=None).mean(dim=1),
        "harmless": ab.unembed_resid(resid_harmless, pos=None).mean(dim=1),
    }
    # rank of token t at component c = number of tokens with a higher logit there
    rank = {side: (l[:, None, :] > l[:, :, None]).sum(dim=-1) for side, l in logits.items()}

    differing = (rank["harmful"] != rank["harmless"]).nonzero()
    assert len(differing) > 0, "fixture gives identical harmful and harmless rankings; test would be vacuous"
    component, token = (int(x) for x in differing[0])
    expected = (labels[component], int(rank["harmful"][component, token]), int(rank["harmless"][component, token]))
    assert expected[1] != expected[2]
    assert ab.create_layer_rankings([token])[component] == expected

    top = int(logits["harmful"][component].argmax())
    assert ab.create_layer_rankings([top])[component][1] == 0          # rank 0 is the top logit
    other = int(logits["harmless"][component].argmin())
    row = ab.create_layer_rankings([top], token_set_b=[other])[component]
    assert row == (labels[component], 0, ab.model.cfg.d_vocab - 1)     # token_set_b is ranked on the harmless side
