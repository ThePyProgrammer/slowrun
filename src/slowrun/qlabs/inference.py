"""Autoregressive generation for the portable Tiny Track GPT.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import torch

from slowrun.data.constants import BOS_ID


@torch.no_grad()
def generate(model, encoder, prompt, max_new_tokens=120, temperature=0.7, top_k=40):
    cfg = model.config
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    ids = [BOS_ID] + encoder.encode_ordinary(prompt)
    try:
        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-cfg.sequence_len:]], device=device)
            # [1, context_time, logical_vocab] -> final token's [logical_vocab] distribution.
            logits = model(x, iterations=cfg.num_iterations)[0, -1]
            logits[BOS_ID] = -float("inf")
            if temperature <= 0:
                token = logits.argmax().item()
            else:
                logits = logits / temperature
                if 0 < top_k < logits.numel():
                    logits[logits < logits.topk(top_k).values[-1]] = -float("inf")
                token = torch.multinomial(logits.softmax(-1), 1).item()
            ids.append(token)
    finally:
        model.train(was_training)
    return encoder.decode(ids[1:])
