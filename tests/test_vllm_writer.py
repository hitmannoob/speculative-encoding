"""CPU unit tests for ``speculative_encoding.serving.vllm_writer.VLLMCacheWriter``.

Checks exact fp32 parity against Hugging Face's ``ModelInterface.write_prefix`` + ``UnifiedHead``
for both Llama/Mistral-style (no k_norm) and Qwen3-style (per-head k_norm) full-attention models,
chunking invariance, fused QKV with bias, and interleaved RoPE.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from speculative_encoding.encode import prefix_from_cache
from speculative_encoding.serving.vllm_writer import VLLMCacheWriter, _apply_rope_keys
from speculative_encoding.translator.hf import ModelInterface
from speculative_encoding.translator.model import TargetGeometry, UnifiedConfig, UnifiedHead


def _hf_to_vllm_decoder(hf_model, max_pos: int = 128):
    """Build a duck-typed vLLM decoder (fused ``qkv_proj`` + ``cos_sin_cache``) from a real HF
    Llama/Qwen3 model so ``VLLMCacheWriter`` can be checked bit-for-bit against HF."""

    dec = hf_model.model
    pos = torch.arange(max_pos)
    dummy = torch.zeros((1, max_pos, hf_model.config.hidden_size), dtype=torch.float32)
    cos, sin = dec.rotary_emb(dummy, pos.view(1, -1))
    # HF returns [1, max_pos, head_dim] with cos/sin duplicated across halves; vLLM stores half.
    half = cos.shape[-1] // 2
    cos_sin_cache = torch.cat((cos[0, :, :half], sin[0, :, :half]), dim=-1).contiguous()
    rope = SimpleNamespace(
        cos_sin_cache=cos_sin_cache, rotary_dim=cos.shape[-1], is_neox_style=True)

    vllm_layers = []
    for layer in dec.layers:
        attn = layer.self_attn
        q_w, k_w, v_w = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight
        qkv_w = torch.cat((q_w, k_w, v_w), dim=0)
        biases = (attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias)
        qkv_b = None if all(b is None for b in biases) else torch.cat(biases, dim=0)
        qkv_proj = SimpleNamespace(
            weight=qkv_w, bias=qkv_b,
            output_sizes=[q_w.shape[0], k_w.shape[0], v_w.shape[0]])
        vllm_attn = SimpleNamespace(
            head_dim=attn.head_dim,
            q_size=q_w.shape[0],
            kv_size=k_w.shape[0],
            qkv_proj=qkv_proj,
            k_norm=getattr(attn, "k_norm", None),
            rotary_emb=rope,
        )
        vllm_layer = torch.nn.Module()
        vllm_layer.input_layernorm = layer.input_layernorm
        vllm_layer.self_attn = vllm_attn
        vllm_layers.append(vllm_layer)

    return SimpleNamespace(embed_tokens=dec.embed_tokens, layers=vllm_layers)


@pytest.mark.parametrize("kind", ["llama", "qwen3"])
def test_vllm_writer_matches_hf_write_prefix(kind):
    torch.manual_seed(42)
    if kind == "llama":
        cfg = LlamaConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=128, attention_bias=True)
        model = LlamaForCausalLM(cfg).eval()
    else:
        cfg = Qwen3Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=128)
        model = Qwen3ForCausalLM(cfg).eval()

    iface = ModelInterface(model, name=f"tiny-{kind}", check=True)
    header_ids = torch.tensor([5, 11, 23, 7])
    doc_ids = torch.tensor([12, 19, 31, 44, 55, 66, 77, 88, 99, 101, 102, 103, 104])
    header_len, doc_len = len(header_ids), len(doc_ids)
    positions = torch.arange(header_len, header_len + doc_len)

    # Build a small UnifiedHead and random decoder states.
    u_cfg = UnifiedConfig(width=32, heads=4, ffn=64, decoder_streams=4, output_bias=True)
    head = UnifiedHead(TargetGeometry(cfg.num_hidden_layers, cfg.hidden_size), u_cfg).eval()
    states = torch.randn(doc_len, 4, 32)

    # Reference path: UnifiedHead -> HF ModelInterface.write_prefix -> prefix_from_cache.
    with torch.no_grad():
        hidden = head(states)
        header_cache = iface.native_prefix(header_ids)
        header_pref = prefix_from_cache(iface, header_cache, header_len)
        header_kv = torch.stack([header_pref["kv"][i] for i in range(cfg.num_hidden_layers)])
        cache, _ = iface.write_prefix(doc_ids, hidden, header_cache, positions)
        ref_dict = prefix_from_cache(iface, cache, header_len + doc_len)
        ref = torch.stack([ref_dict["kv"][i] for i in range(cfg.num_hidden_layers)])

    # VLLMCacheWriter path (fused head + K/V only, chunked).
    vllm_dec = _hf_to_vllm_decoder(model)
    writer = VLLMCacheWriter(vllm_dec, head=head, chunk=5)

    assert torch.allclose(writer.embed(doc_ids), iface.embed(doc_ids), atol=0.0)

    got_hidden = writer.write_hidden(hidden, positions, header_kv, chunk=5)
    got_doc = writer.write_document(states, positions, header_kv, chunk=5)
    got_single = writer.write_document(states, positions, header_kv, chunk=1024)

    assert got_hidden.shape == ref.shape
    assert torch.allclose(got_hidden, ref, atol=1e-5, rtol=1e-5), (got_hidden - ref).abs().max()
    assert torch.allclose(got_doc, ref, atol=1e-5, rtol=1e-5), (got_doc - ref).abs().max()
    assert torch.allclose(got_doc, got_single, atol=1e-6, rtol=1e-6)


def test_rope_interleaved_and_partial_rotary():
    torch.manual_seed(0)
    # 2 layers, 5 tokens, 2 kv_heads, head_dim=8, rotary_dim=4 (partial)
    k = torch.randn(2, 5, 2, 8)
    pos = torch.tensor([3, 4, 5, 6, 7])
    angles = torch.randn(16, 2)
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)  # [16, 4]
    out = _apply_rope_keys(k, pos, cache, rotary_dim=4, is_neox_style=False)
    # Tail (unrotated dims 4..8) untouched.
    assert torch.equal(out[..., 4:], k[..., 4:])
    # Verify exact rotation on interleaved pairs (0,1) and (2,3).
    cos, sin = angles[pos].cos().view(1, 5, 1, 2), angles[pos].sin().view(1, 5, 1, 2)
    expected_even = k[..., :4:2] * cos - k[..., 1:4:2] * sin
    expected_odd = k[..., 1:4:2] * cos + k[..., :4:2] * sin
    assert torch.allclose(out[..., :4:2], expected_even, atol=1e-6)
    assert torch.allclose(out[..., 1:4:2], expected_odd, atol=1e-6)


def test_registry_evict_name(monkeypatch):
    import sys
    import types

    if "vllm" not in sys.modules:
        base_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")
        base_mod.KVConnectorBase_V1 = type("KVConnectorBase_V1", (), {"__init__": lambda *a, **k: None})
        base_mod.KVConnectorMetadata = type("KVConnectorMetadata", (), {})
        for mod_name in (
            "vllm", "vllm.distributed", "vllm.distributed.kv_transfer",
            "vllm.distributed.kv_transfer.kv_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1",
        ):
            monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
        monkeypatch.setitem(
            sys.modules, "vllm.distributed.kv_transfer.kv_connector.v1.base", base_mod)

    from speculative_encoding.serving import vllm_connector as VC

    reg = VC.CrossModelRegistry()
    key = reg.add_document("hello world")
    reg.add_memory(key, "src", object())
    prefix = torch.zeros(2, 2, 4, 2, 8)
    name = reg.add_translated(key, "tgt", prefix, name="test-evict-prefix")
    assert name in VC.STORE
    assert reg.documents[key].translated["tgt"] == name

    reg.evict_name(name, "tgt")
    assert name not in VC.STORE
    assert "tgt" not in reg.documents[key].translated
    # Idempotent when called a second time.
    reg.evict_name(name, "tgt")


def test_connector_skips_subblock_tail_retranslation(monkeypatch):
    import sys
    import types

    if "vllm" not in sys.modules:
        base_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")
        base_mod.KVConnectorBase_V1 = type("KVConnectorBase_V1", (), {"__init__": lambda *a, **k: None})
        base_mod.KVConnectorMetadata = type("KVConnectorMetadata", (), {})
        for mod_name in (
            "vllm", "vllm.distributed", "vllm.distributed.kv_transfer",
            "vllm.distributed.kv_transfer.kv_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1",
        ):
            monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
        monkeypatch.setitem(
            sys.modules, "vllm.distributed.kv_transfer.kv_connector.v1.base", base_mod)

    from speculative_encoding.serving import vllm_connector as VC

    reg = VC.CrossModelRegistry()
    key = reg.add_document("doc")
    prefix_ids = tuple(range(100, 138))  # 38 tokens -> 2 full blocks (32) + 6 tail tokens
    reg.add_target_ids(key, "tgt", prefix_ids, header_tokens=2)
    calls = []
    reg.add_memory(key, "src", object())
    reg.translate = lambda *a: calls.append(a)

    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(model="tgt"),
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"target": "tgt", "evict_after_load": True}),
    )
    conn = VC.CrossModelKVConnector(cfg, role=None)
    conn.registry = reg

    req = SimpleNamespace(
        request_id="r1", kv_transfer_params=None,
        prompt_token_ids=list(prefix_ids) + [999, 998])
    # 32 of 38 tokens already in vLLM's prefix cache (6 < block_size=16 missing) -> skip re-translate.
    matched, is_async = conn.get_num_new_matched_tokens(req, num_computed_tokens=32)
    assert (matched, is_async) == (0, False)
    assert calls == []
