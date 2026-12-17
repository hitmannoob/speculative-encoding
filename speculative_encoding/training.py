"""Training a new source's or target's weights against the frozen translator (the paper's two stages).

Only the added model's tensors train (``checkpoints.add_source``: its encoder gains, input
maps and per-stream state; or ``checkpoints.add_target``: its output head); the shared
encoder and decoder blocks, other models' adapters and every base model stay frozen. Each
step reads one document:

* **Stage 1, cache fitting** (``kv_loss``, the paper's eq. 7): the translated keys and values
  of every document token, layer and KV head against the target's native cache, each head's
  error divided by that head's native RMS so every head, and keys against values, count
  equally.
* **Stage 2, distillation** (``kl_loss``, eq. 8): the target's next-token distribution over
  the answer tokens, teacher-forced after the translated cache, against the same after its
  native cache: ``KL(native || translated)`` averaged over answer tokens.

With several targets in a step, ``balanced_gradient`` rescales each target's gradient to the
mean gradient norm before averaging (eq. 9, GradNorm-style), then the result is clipped.

Targets: full-attention decoders (``ModelInterface.all_full_attention``), whose cache is
exactly ``write_prefix``'s keys and values, and looped decoders
(``looped_target.LoopedTarget``), whose target streams are every visit's attention inputs and
whose cache is compared visit by visit (a sliding-window visit over the tokens its cache keeps).
Sliding-window and linear-attention ``ModelInterface`` targets need the hybrid writer's state
losses and are not supported here yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from speculative_encoding import prompts as se_prompts
from speculative_encoding import settings
from speculative_encoding.checkpoints import SOURCE_PARAMETERS
from speculative_encoding.translator.model import UnifiedBlock, _key


# ---- Parameters --------------------------------------------------------------------------------

def target_parameters(translator, target: str) -> list[torch.nn.Parameter]:
    return list(translator.heads[_key(target)].parameters())


def freeze_all_but_target(translator, target: str) -> list[torch.nn.Parameter]:
    """Freeze every translator weight except ``target``'s head; returns its parameters."""

    translator.requires_grad_(False)
    trainable = target_parameters(translator, target)
    for parameter in trainable:
        parameter.requires_grad_(True)
    return trainable


def source_parameters(translator, source: str) -> list[torch.nn.Parameter]:
    name = _key(source)
    return [getattr(translator.encoder, part)[name] for part in SOURCE_PARAMETERS]


def freeze_all_but_source(translator, source: str) -> list[torch.nn.Parameter]:
    """Freeze every translator weight except ``source``'s tensors; returns those."""

    translator.requires_grad_(False)
    trainable = source_parameters(translator, source)
    for parameter in trainable:
        parameter.requires_grad_(True)
    return trainable


_BLOCK_FORWARD = UnifiedBlock.forward


def _checkpointed_forward(self, x, **kwargs):
    if not torch.is_grad_enabled():
        return _BLOCK_FORWARD(self, x, **kwargs)
    return checkpoint(_BLOCK_FORWARD, self, x, use_reentrant=False, **kwargs)


def checkpoint_blocks(translator, enabled: bool = True) -> None:
    """Recompute every shared block's activations in the backward pass instead of keeping
    them (the encoder runs over every source stream of every token: 49 rows per Inkling
    token)."""

    for block in (*translator.encoder.blocks, *translator.decoder.blocks):
        if enabled:
            block.forward = _checkpointed_forward.__get__(block)
        else:  # back to the class's forward (the fast-inference executor, when installed)
            block.__dict__.pop("forward", None)


# ---- One document, one target ------------------------------------------------------------------

@dataclass
class Prepared:
    """The no-grad half of one (document, target) step: alignment tensors, the target's
    header cache and its native references."""

    target: str
    doc: se_prompts.DocumentTensors
    header_ids: list
    doc_ids: torch.Tensor
    header_cache: object
    native_kv: dict | None = None  # stage 1: {layer or visit: (keys, values)}, document tokens
    continuation_ids: torch.Tensor | None = None  # stage 2: after_ids + answer ids
    answer_start: int = 0  # index in continuation_ids of the first answer token
    native_logprobs: torch.Tensor | None = None  # stage 2: [answer tokens, vocab]


@torch.no_grad()
def prepare(interface, sample, source_rows, device, *, stage: int) -> Prepared:
    """``sample``: ``prompts.make_sample`` for this target; ``source_rows``: the source's
    rows of ``sample.source.doc_ids`` ``[tokens, streams, width]`` on ``device``."""

    looped = hasattr(interface, "target_streams")
    if not (looped or interface.all_full_attention):
        raise NotImplementedError(f"{interface.name}: only full-attention or looped targets "
                                  "train here")
    header = list(sample.target.header_ids)
    doc_ids = torch.tensor(sample.target.doc_ids, device=device)
    doc = se_prompts.document_tensors(sample, source_rows, interface, device)
    header_cache = interface.native_prefix(torch.tensor(header, device=device))
    prepared = Prepared(interface.name, doc, header, doc_ids, header_cache)
    start, tokens = len(header), int(doc_ids.numel())
    if stage == 1:
        native = interface.native_prefix(torch.tensor(header + sample.target.doc_ids,
                                                      device=device))
        if looped:
            # The document is the last ``tokens`` positions; a sliding-window visit keeps fewer.
            prepared.native_kv = {}
            for visit, layer in enumerate(interface.visits):
                cached = native.layers[layer + interface._cache_offset(visit)]
                keep = min(tokens, cached.keys.shape[2])
                prepared.native_kv[visit] = (cached.keys[0, :, -keep:].float(),
                                             cached.values[0, :, -keep:].float())
            return prepared
        prepared.native_kv = {
            layer: (native.layers[layer].keys[0, :, start:start + tokens].float(),
                    native.layers[layer].values[0, :, start:start + tokens].float())
            for layer in interface.kv_layers}
        return prepared
    after, answer = list(sample.target.after_ids), list(sample.target.target_ids)
    if not answer:
        raise ValueError("stage 2 needs answer tokens (a task sample with target text)")
    ids = torch.tensor(header + sample.target.doc_ids + after + answer, device=device)
    hidden = interface.hidden(ids)
    # Position p predicts token p + 1: the answer tokens are predicted from the positions
    # just before them.
    first = start + tokens + len(after) - 1
    logits = interface.logits(hidden[first:first + len(answer)]).float()
    prepared.continuation_ids = torch.tensor(after + answer, device=device)
    prepared.answer_start = len(after)
    prepared.native_logprobs = logits.log_softmax(-1)
    return prepared


def translate(translator, source: str, prepared: Prepared, interface) -> torch.Tensor:
    """The predicted target layer inputs ``[doc tokens, layers, width]`` (with grad)."""

    doc = prepared.doc
    device = doc.target_embeds.device
    with settings.autocast(device):
        hidden, _ = translator.decode(prepared.target, source, doc.target_embeds,
                                      doc.source_rows, doc.source_positions,
                                      doc.target_positions, doc.limits)
    return hidden.to(interface.dtype)


def kv_loss(interface, prepared: Prepared, hidden: torch.Tensor) -> torch.Tensor:
    """Eq. 7: per-entry squared error of the translated keys and values, each KV head's
    error divided by its native mean square, averaged over layers, heads and tokens."""

    options = {"tail": 0} if hasattr(interface, "target_streams") else {}
    _, calls = interface.write_prefix(prepared.doc_ids, hidden, prepared.header_cache,
                                      prepared.doc.target_positions, capture=True, **options)
    terms = []
    for layer, (native_keys, native_values) in prepared.native_kv.items():
        keys, values = calls[layer]
        keep = native_keys.shape[1]
        keys, values = keys[..., -keep:, :], values[..., -keep:, :]
        for got, want in ((keys[0].float(), native_keys), (values[0].float(), native_values)):
            scale = want.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)  # per head
            terms.append(((got - want).square() / scale).mean())
    return torch.stack(terms).mean()


def kl_loss(interface, prepared: Prepared, hidden: torch.Tensor) -> torch.Tensor:
    """Eq. 8: ``KL(native || translated)`` of the answer tokens' next-token distributions,
    teacher-forced after the translated cache, averaged over answer tokens."""

    cache, _ = interface.write_prefix(prepared.doc_ids, hidden, prepared.header_cache,
                                      prepared.doc.target_positions)
    start = len(prepared.header_ids) + int(prepared.doc_ids.numel())
    ids = prepared.continuation_ids
    positions = torch.arange(start, start + ids.numel(), device=ids.device)
    out = interface.forward(ids, positions, cache)
    first = prepared.answer_start - 1
    answer = prepared.native_logprobs.shape[0]
    logprobs = interface.logits(out[first:first + answer]).float().log_softmax(-1)
    native = prepared.native_logprobs
    return (native.exp() * (native - logprobs)).sum(-1).mean()


def loss_for(stage: int, interface, prepared: Prepared, hidden: torch.Tensor) -> torch.Tensor:
    return (kv_loss if stage == 1 else kl_loss)(interface, prepared, hidden)


# ---- Gradient balancing and schedule -----------------------------------------------------------

def balanced_gradient(gradients: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    """Eq. 9: ``mean_m (nu / |g_m|) g_m`` with ``nu`` the mean of the per-target norms
    ``|g_m|`` (one list of per-parameter gradients per target)."""

    norms = [torch.sqrt(sum(g.float().square().sum() for g in grads)) for grads in gradients]
    nu = torch.stack(norms).mean()
    out = []
    for index in range(len(gradients[0])):
        out.append(torch.stack([(nu / norm.clamp_min(1e-12)) * grads[index].float()
                                for grads, norm in zip(gradients, norms)]).mean(0))
    return out


def learning_rate(step: int, *, base: float, warmup: int, steps: int, schedule: str) -> float:
    """Linear warmup, then constant or cosine decay to 10% of ``base``."""

    if step < warmup:
        return base * (step + 1) / warmup
    if schedule == "constant":
        return base
    progress = min(1.0, (step - warmup) / max(1, steps - warmup))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


__all__ = ["Prepared", "balanced_gradient", "checkpoint_blocks", "freeze_all_but_source",
           "freeze_all_but_target", "target_parameters",
           "kl_loss", "kv_loss", "learning_rate", "loss_for", "prepare", "source_parameters",
           "translate"]
