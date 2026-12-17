"""Looped sources (speculative_encoding.looped) on CPU: a tiny random Inkling2Loop decoder with
the real Inkling 2 Mini tokenizer (downloaded once, a few MB), a tiny random Qwen3 target and a
small random translator with the looped model added as a source.

    uv run pytest tests/test_looped.py -q
"""

from __future__ import annotations

import pytest
import torch

from speculative_encoding import checkpoints, looped
from speculative_encoding import prompts as se_prompts
from speculative_encoding.models import CATALOG, load_tokenizer
from speculative_encoding.translator.hf import ModelInterface
from speculative_encoding.translator.model import UnifiedConfig, UnifiedTranslator, _key

DOCUMENT = (
    "The Harbor Lease was signed on 3 March 2021 by Mira Okafor for the landlord and by "
    "Tomas Reyes for Bluewater Cargo. The rent is 4,200 euros a month, due on the first "
    "working day. Either side may end the lease with ninety days of written notice.")
LOOPED, TARGET = "inkling2-mini", "tiny-qwen3"


@pytest.fixture(scope="module")
def inkling_tokenizer():
    import transformers

    if not hasattr(transformers, "Inkling2LoopForCausalLM"):
        pytest.skip("Inkling 2 Mini (inkling2_loop) requires transformers >= 5.24.1")
    try:
        return load_tokenizer(LOOPED)
    except (OSError, ValueError) as error:  # offline and not cached
        pytest.skip(f"Inkling 2 Mini tokenizer unavailable: {error}")


def tiny_inkling(vocab_size: int, seed: int = 0) -> looped.LoopedSource:
    """6 layers in blocks of 2; layers 2-3 run three times: 10 visits, 11 streams."""

    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    config = Inkling2LoopTextConfig(
        vocab_size=vocab_size, unpadded_vocab_size=vocab_size, hidden_size=64,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=16, d_rel=4, rel_extent=32, log_scaling_n_floor=64,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid",
                     "hybrid_sliding", "hybrid"],
        moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2,
        n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=4,
        loop_num_passes=3, loop_gate_rank=8)
    torch.manual_seed(seed)
    model = Inkling2LoopForCausalLM(config).eval().requires_grad_(False)
    with torch.no_grad():
        # Zero-initialized block-attention queries and gates make every visit nearly the
        # same; random ones make visit order observable.
        for name, parameter in model.named_parameters():
            if not parameter.any():
                parameter.normal_(0.0, 0.1)
    return looped.LoopedSource(model, LOOPED)


def tiny_qwen3():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    specials = ["<|bos|>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>"]
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=500, special_tokens=specials, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator([DOCUMENT, "Who signed the lease?"] * 4, trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<|bos|>", eos_token="<|end|>",
        pad_token="<|end|>", chat_template=(
            "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}"))
    torch.manual_seed(1)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=3,
        max_position_embeddings=1024, tie_word_embeddings=False)).eval().requires_grad_(False)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return ModelInterface(model, TARGET), tokenizer


def test_visit_layout_matches_the_real_config():
    import transformers
    from transformers import AutoConfig

    if not hasattr(transformers, "Inkling2LoopForCausalLM"):
        pytest.skip("Inkling 2 Mini (inkling2_loop) requires transformers >= 5.24.1")
    spec = CATALOG[LOOPED]
    try:
        config = AutoConfig.from_pretrained(spec.hf_id, revision=spec.revision)
    except (OSError, ValueError) as error:
        pytest.skip(f"Inkling 2 Mini config unavailable: {error}")
    visits = looped.visit_layers(config)
    assert len(visits) == 48 and looped.source_streams(config) == 49
    assert visits[:8] == [0, 1, 2, 3, 4, 5, 6, 7] and visits[-6:] == [18, 19, 20, 21, 22, 23]
    assert looped.visit_label(config, 8) == "L8 pass 1"
    assert looped.visit_label(config, 8 + 2 * 12) == "L8 pass 3"
    assert looped.visit_label(config, 47) == "L23"


def test_chat_layout_renders_with_the_patched_template(inkling_tokenizer):
    layout = se_prompts.chat_layout(inkling_tokenizer, "user")
    assert layout.header.endswith("<|message_user|><|content_text|>")
    assert "Thinking effort level: 0<|end_message|>" in layout.header
    assert layout.after.endswith(looped.ANSWER_HEADER)
    # Patching is idempotent.
    template = inkling_tokenizer.chat_template
    assert looped.patch_chat_template(inkling_tokenizer).chat_template == template


def test_streams_are_the_native_hidden_states(inkling_tokenizer):
    source = tiny_inkling(len(inkling_tokenizer))
    assert source.check_report["streams"] == 11 and source.check_report["stream_error"] == 0.0
    assert source.source_geometry().streams == 11
    ids = source.probe_ids(9)
    rows = source.read_hidden_states(ids)
    # Loop passes 2 and 3 restart from the pre-loop state, so a pass-2 visit differs from
    # the same layer's pass-1 visit.
    assert not torch.allclose(rows[:, 3], rows[:, 5])
    host = source.source_rows_host(ids[:3].tolist(), ids[3:].tolist(), "cpu")
    assert tuple(host.shape) == (6, 11, 64)
    torch.testing.assert_close(host[0:6], rows[3:], rtol=0, atol=0)


def test_chunked_prefill_matches_one_forward(inkling_tokenizer):
    source = tiny_inkling(len(inkling_tokenizer))
    source.model.float()
    ids = source.probe_ids(40)  # longer than the 16-token sliding window
    whole = source.read_hidden_states(ids)
    for chunk in (7, 16, 25):
        torch.testing.assert_close(source.read_hidden_states(ids, chunk), whole,
                                   rtol=1e-4, atol=1e-5)
    source.chunk = 7
    host = source.source_rows_host(ids[:5].tolist(), ids[5:].tolist(), "cpu")
    torch.testing.assert_close(host[0:35], whole[5:], rtol=1e-4, atol=1e-5)


def test_add_source_and_state_round_trip():
    config = UnifiedConfig(width=32, heads=4, ffn=64, experts=4, top_k=2, encoder_blocks=1,
                           decoder_blocks=1, window=4)
    sources = {"a": {"streams": 5, "width": 16}, "b": {"streams": 9, "width": 24}}
    translator = UnifiedTranslator({"a": {"layers": 4, "width": 16}}, source_geometries=sources,
                                   config=config)
    geometry = checkpoints.SourceGeometry(streams=11, width=64)
    checkpoints.add_source(translator, "new", geometry, state_init="depth_mean")
    state = translator.encoder.states[_key("new")]
    assert tuple(state.shape) == (11, 32)
    # The first and last streams average the other sources' first and last states.
    first = (translator.encoder.states["a"][0] + translator.encoder.states["b"][0]) / 2
    torch.testing.assert_close(state[0], first)
    saved = {name: value.clone() for name, value in
             checkpoints.source_state(translator, "new").items()}
    with torch.no_grad():
        translator.encoder.maps[_key("new")].zero_()
    checkpoints.load_source_state(translator, "new", saved)
    torch.testing.assert_close(translator.encoder.maps[_key("new")], saved["encoder.maps.new"])
    with pytest.raises(ValueError):
        checkpoints.add_source(translator, "new", geometry)


def test_encode_and_answer_from_a_looped_source(inkling_tokenizer):
    from speculative_encoding.api import SpeculativeEncoder

    source = tiny_inkling(len(inkling_tokenizer))
    target, target_tokenizer = tiny_qwen3()
    config = UnifiedConfig(width=64, heads=4, ffn=128, experts=4, top_k=2, encoder_blocks=1,
                           decoder_blocks=2, window=8)
    torch.manual_seed(2)
    translator = UnifiedTranslator({TARGET: target.target_geometry()},
                                   source_geometries={}, config=config)
    checkpoints.add_source(translator, LOOPED, source.source_geometry())
    with torch.no_grad():  # zero output maps would leave the cache blind to the source
        for parameter in translator.parameters():
            if parameter.dim() > 1 and not parameter.any():
                parameter.normal_(0.0, 0.05)
    encoder = SpeculativeEncoder(
        translator, LOOPED, TARGET, device="cpu",
        models={LOOPED: (source, inkling_tokenizer), TARGET: (target, target_tokenizer)})
    assert not encoder.park_source
    question = encoder.question("Who signed the lease for Bluewater Cargo?", max_tokens=8)
    doc = encoder.encode(DOCUMENT, questions=[question])
    assert doc.full.doc_tokens > 20
    answer = encoder.answer_hf(doc.full, [question])[0]
    assert len(answer["ids"]) >= 1
    # The cache depends on the looped source's streams.
    rows = encoder.source_rows(DOCUMENT)
    assert rows.shape[1:] == (11, 64)
    other = encoder.encode(DOCUMENT, source_rows=rows.roll(1, dims=0)).full.prefix
    assert not torch.equal(other, doc.full.prefix)


def test_a_checkpoint_loads_with_no_sources(tmp_path):
    config = UnifiedConfig(width=32, heads=4, ffn=64, experts=4, top_k=2, encoder_blocks=1,
                           decoder_blocks=1, window=4)
    translator = UnifiedTranslator({"t": {"layers": 4, "width": 16}},
                                   source_geometries={"s": {"streams": 5, "width": 16}},
                                   config=config)
    checkpoints.write_split(translator, tmp_path, dtype=None)
    bare = checkpoints.load_checkpoint(tmp_path, sources=[], targets=["t"])
    assert bare.sources == {} and not len(bare.encoder.states)
    references = checkpoints.checkpoint_states(tmp_path)
    assert list(references) == ["s"] and tuple(references["s"].shape) == (5, 32)
    with pytest.raises(ValueError):
        checkpoints.add_source(bare, LOOPED, checkpoints.SourceGeometry(11, 64),
                               state_init="depth_mean")
    checkpoints.add_source(bare, LOOPED, checkpoints.SourceGeometry(11, 64),
                           state_init="depth_mean", references=references)
    assert list(bare.sources) == [LOOPED]
    torch.testing.assert_close(bare.encoder.states[_key(LOOPED)][-1], references["s"][-1])


def test_load_resolved_attaches_extra_adapters_and_wires_api(tmp_path, inkling_tokenizer):
    from speculative_encoding.api import SpeculativeEncoder

    source = tiny_inkling(len(inkling_tokenizer))
    target, target_tokenizer = tiny_qwen3()
    config = UnifiedConfig(width=64, heads=4, ffn=128, experts=4, top_k=2, encoder_blocks=1,
                           decoder_blocks=1, window=8)
    torch.manual_seed(7)
    base = UnifiedTranslator({TARGET: target.target_geometry()},
                             source_geometries={TARGET: target.source_geometry()}, config=config)
    base_dir = tmp_path / "split"
    checkpoints.write_split(base, base_dir, dtype=None)

    # Save Inkling source and target adapters separately, as in the extra HF repo.
    checkpoints.add_source(base, LOOPED, source.source_geometry())
    checkpoints.add_target(base, LOOPED, checkpoints.TargetGeometry(20, 64), state_init="random")
    src_path = tmp_path / f"source-{LOOPED}.pt"
    tgt_path = tmp_path / f"target-{LOOPED}.pt"
    torch.save(checkpoints.source_state(base, LOOPED), src_path)
    torch.save(checkpoints.target_state(base, LOOPED), tgt_path)

    found_send = checkpoints.Resolved(
        checkpoint=base_dir, revision="deadbeef", source=LOOPED, target=TARGET,
        extra_sources={LOOPED: src_path})
    loaded_send = checkpoints.load_resolved(found_send)
    assert set(loaded_send.sources) == {LOOPED} and set(loaded_send.targets) == {TARGET}
    torch.testing.assert_close(
        loaded_send.encoder.maps[_key(LOOPED)], base.encoder.maps[_key(LOOPED)])

    enc = SpeculativeEncoder.from_pretrained(
        found_send, LOOPED, TARGET, device="cpu",
        models={LOOPED: (source, inkling_tokenizer), TARGET: (target, target_tokenizer)})
    assert enc.translator_revision == "deadbeef"
    assert enc.encode(DOCUMENT).full.doc_tokens > 20

    found_recv = checkpoints.Resolved(
        checkpoint=base_dir, revision="deadbeef", source=TARGET, target=LOOPED,
        extra_targets={LOOPED: tgt_path})
    loaded_recv = checkpoints.load_resolved(found_recv)
    assert set(loaded_recv.sources) == {TARGET} and set(loaded_recv.targets) == {LOOPED}
    torch.testing.assert_close(
        loaded_recv.head(LOOPED).state, base.head(LOOPED).state)


def test_resolve_falls_back_to_extra_repo_only_when_missing(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import huggingface_hub

    base_files = [
        "translator/meta.json", "translator/encoder.pt", "translator/decoder.pt",
        "translator/adapter-qwen3-14b.pt",
    ]
    calls = []

    class FakeApi:
        def __init__(self, token=None):
            pass

        def model_info(self, repo_id, revision=None):
            return SimpleNamespace(
                sha="0" * 40,
                siblings=[SimpleNamespace(rfilename=f) for f in base_files])

    def fake_download(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        dest = tmp_path / repo_id.replace("/", "_") / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith("meta.json"):
            dest.write_text(json.dumps({"config": {"endpoints": ["qwen3-14b"]}}))
        else:
            dest.write_bytes(b"")
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    # Inkling not in base repo -> downloads source adapter from inkling_repo_id.
    found = checkpoints.resolve(LOOPED, "qwen3-14b")
    assert LOOPED in found.extra_sources and not found.extra_targets
    assert (checkpoints.INKLING_REPO_ID, f"source-{LOOPED}.pt") in calls

    # Base repo now includes Inkling -> no extra repo download.
    calls.clear()
    base_files.append(f"translator/adapter-{LOOPED}.pt")
    found2 = checkpoints.resolve("qwen3-14b", LOOPED)
    assert not found2.extra_sources and not found2.extra_targets
    assert all(repo == checkpoints.REPO_ID for repo, _ in calls)
