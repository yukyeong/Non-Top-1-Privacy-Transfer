"""Local checkpoint loading and the frozen public reference."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def reseed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_digest(folder):
    folder = Path(folder)
    parts = [folder / "config.json"] + sorted(folder.glob("model*.safetensors"))
    if len(parts) == 1:
        parts += sorted(folder.glob("pytorch_model*.bin"))
    if len(parts) == 1:
        raise FileNotFoundError(f"No local HF checkpoint in {folder}")
    h = hashlib.sha256()
    for p in parts:
        h.update(f"{p.name}:{sha256(p)}\n".encode())
    return h.hexdigest()


def tokenizer(folder):
    if not Path(folder).is_dir():
        raise ValueError(f"Provide a local trusted checkpoint: {folder}")
    tok = AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if not tok.is_fast or sorted(tok.get_vocab().values()) != list(range(len(tok))):
        raise ValueError("A fast tokenizer with consecutive IDs is required")
    return tok


def vocabulary_digest(tok):
    config = json.loads(tok.backend_tokenizer.to_str())
    for transient in ("padding", "truncation"):
        config.pop(transient, None)
    body = json.dumps([config, tok.special_tokens_map], sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def load_lm(folder, tok, device, *, frozen):
    if not Path(folder).is_dir():
        raise FileNotFoundError(f"Missing local checkpoint directory: {folder}")
    model = AutoModelForCausalLM.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False
    )
    if model.get_output_embeddings().weight.shape[0] < len(tok):
        raise ValueError("Output vocabulary does not cover tokenizer")
    model = model.float().to(device)
    model.requires_grad_(not frozen)
    model.train(not frozen)
    return model


def public_reference(folder, tok, device):
    return load_lm(folder, tok, device, frozen=True)


def rank_ids(logits, lo, hi):
    """One-based inclusive ranks. Stable ties preserve ascending token ID."""
    if not 2 <= lo <= hi <= logits.shape[-1]:
        raise ValueError("Band must be a nonempty subset of ranks 2..V")
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite public scores")
    return torch.argsort(logits, dim=-1, descending=True, stable=True)[..., lo-1:hi]


@dataclass
class Batch:
    tokens: torch.Tensor
    attention: torch.Tensor

    @property
    def valid(self):
        return self.attention[:, 1:].bool()

    @property
    def labels(self):
        return self.tokens[:, 1:][self.valid]

    def logits(self, net, vocab):
        raw = net(input_ids=self.tokens, attention_mask=self.attention, use_cache=False).logits
        # Ignore padded output rows in Pythia. Logits at t predict token t+1.
        return raw[:, :-1, :vocab][self.valid].float()


def pad(rows, device):
    width = max(map(len, rows))
    if min(map(len, rows)) < 2:
        raise ValueError("At least one context and one target required")
    x = [r + [0] * (width - len(r)) for r in rows]
    m = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
    return Batch(torch.tensor(x, device=device), torch.tensor(m, device=device))


def check_window(model, width):
    cap = getattr(model.config, "max_position_embeddings", None)
    if width < 2 or (cap and width > cap):
        raise ValueError(f"Requested window {width} is outside the model limit {cap}")
