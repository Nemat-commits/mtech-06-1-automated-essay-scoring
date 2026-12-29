"""F1: Rubric-aligned multi-task Hugging Face transformer scorer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

DEFAULT_DIMENSIONS: tuple[str, ...] = ("cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions")


class MultiTaskRubricTransformer(nn.Module):
    """Pretrained transformer encoder with one dedicated regression head per rubric dimension."""

    def __init__(self, model_name: str, dimensions: list[str], dropout: float = 0.15) -> None:
        super().__init__()
        self.model_name = model_name
        self.dimensions = list(dimensions)
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        # One explicit regression head per rubric dimension (Brief F1).
        self.heads = nn.ModuleDict({dim: nn.Linear(hidden, 1) for dim in self.dimensions})

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embs = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_embs.size()).float()
        pooled = torch.sum(token_embs * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
        pooled = self.dropout(pooled)
        preds = [self.heads[dim](pooled) for dim in self.dimensions]
        return torch.cat(preds, dim=1)  # shape (batch, n_dims)


class EssayDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        targets: np.ndarray,
        tokenizer: Any,
        max_length: int = 512,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return self.targets.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "targets": self.targets[idx],
        }


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return parts if parts else [text.strip()]


@dataclass
class RubricScorerBundle:
    model: MultiTaskRubricTransformer
    tokenizer: Any
    dimensions: list[str]
    model_name: str
    max_length: int
    score_min: float = 1.0
    score_max: float = 5.0

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        self.model.eval()
        all_preds: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                chunk = texts[i : i + batch_size]
                enc = self.tokenizer(
                    chunk,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                raw = self.model(enc["input_ids"], enc["attention_mask"]).cpu().numpy()
                clipped = np.clip(raw, self.score_min, self.score_max)
                all_preds.append(clipped)
        return np.vstack(all_preds) if all_preds else np.zeros((0, len(self.dimensions)), dtype=np.float64)

    def score_with_evidence(
        self, text: str, top_k_sentences: int = 2, max_probes: int = 40
    ) -> tuple[dict[str, float], dict[str, list[dict[str, Any]]], dict[str, Any]]:
        """Score one essay and extract top evidence sentences via leave-one-sentence-out attribution.

        Returns (scores, evidence, coverage). Coverage reports how many sentences
        were actually probed out of the total, so downstream consumers never have
        to guess whether evidence was computed over the whole essay. When the
        essay has more sentences than max_probes, probes are evenly strided
        across the full essay (not just the opening sentences).
        """
        base_vec = self.predict_batch([text], batch_size=1)[0]
        scores = {dim: round(float(base_vec[i]), 3) for i, dim in enumerate(self.dimensions)}

        sents = split_sentences(text)
        evidence: dict[str, list[dict[str, Any]]] = {}
        coverage: dict[str, Any] = {
            "total_sentences": len(sents),
            "probed_sentences": 0,
            "probe_sentences_capped": False,
            "max_probes": max_probes,
        }
        if len(sents) <= 1:
            for dim in self.dimensions:
                evidence[dim] = [{"sentence": sents[0][:240], "contribution": 0.0}] if sents else []
            coverage["probed_sentences"] = len(sents)
            return scores, evidence, coverage

        if len(sents) <= max_probes:
            probe_indices = list(range(len(sents)))
        else:
            # Evenly strided probes across the whole essay, deterministic.
            stride = len(sents) / max_probes
            probe_indices = sorted({int(i * stride) for i in range(max_probes)})
            coverage["probe_sentences_capped"] = True
        coverage["probed_sentences"] = len(probe_indices)
        ablated_texts = [" ".join(s for j, s in enumerate(sents) if j != idx) for idx in probe_indices]
        ablated_preds = self.predict_batch(ablated_texts, batch_size=10)

        for d_i, dim in enumerate(self.dimensions):
            drops = []
            for p_i, s_idx in enumerate(probe_indices):
                contrib = float(base_vec[d_i] - ablated_preds[p_i, d_i])
                drops.append({"sentence": sents[s_idx][:220], "contribution": round(contrib, 4)})
            drops.sort(key=lambda x: -abs(x["contribution"]))
            evidence[dim] = drops[:top_k_sentences]
        return scores, evidence, coverage

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "model_name": self.model_name,
                "dimensions": self.dimensions,
                "max_length": self.max_length,
                "score_min": self.score_min,
                "score_max": self.score_max,
            },
            directory / "rubric_transformer.pt",
        )
        self.tokenizer.save_pretrained(directory / "tokenizer")

    @classmethod
    def load(cls, directory: Path) -> RubricScorerBundle:
        # weights_only=True: checkpoint holds only tensors + primitive metadata
        # (see save()), so unpickling arbitrary code is unnecessary and unsafe.
        ckpt = torch.load(directory / "rubric_transformer.pt", map_location="cpu", weights_only=True)
        model = MultiTaskRubricTransformer(ckpt["model_name"], ckpt["dimensions"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer")
        return cls(
            model=model,
            tokenizer=tokenizer,
            dimensions=ckpt["dimensions"],
            model_name=ckpt["model_name"],
            max_length=int(ckpt["max_length"]),
            score_min=float(ckpt["score_min"]),
            score_max=float(ckpt["score_max"]),
        )


def train_rubric_model(
    train_texts: list[str],
    train_targets: np.ndarray,
    val_texts: list[str],
    val_targets: np.ndarray,
    dimensions: list[str],
    model_name: str = "prajjwal1/bert-tiny",
    max_length: int = 512,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 3e-4,
    seed: int = 42,
    length_invariance_texts: list[str] | None = None,
    length_inv_weight: float = 0.25,
) -> tuple[RubricScorerBundle, list[dict[str, float]]]:
    """Train multi-task rubric transformer on CPU with SmoothL1 loss + optional length-invariance term."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = MultiTaskRubricTransformer(model_name=model_name, dimensions=dimensions)
    train_ds = EssayDataset(train_texts, train_targets, tokenizer, max_length=max_length)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.SmoothL1Loss(beta=0.5)
    history: list[dict[str, float]] = []

    bundle = RubricScorerBundle(
        model=model,
        tokenizer=tokenizer,
        dimensions=list(dimensions),
        model_name=model_name,
        max_length=max_length,
    )

    for ep in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        for batch in loader:
            optimizer.zero_grad()
            preds = model(batch["input_ids"], batch["attention_mask"])
            loss = criterion(preds, batch["targets"])
            # Lightweight length-invariance consistency penalty on first minibatch pair if provided.
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        # Paired adversarial consistency update (F2 control inside training loop!)
        if length_invariance_texts:
            model.train()
            n_pair = min(8, len(train_texts), len(length_invariance_texts))
            enc_a = tokenizer(train_texts[:n_pair], truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            enc_b = tokenizer(length_invariance_texts[:n_pair], truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            optimizer.zero_grad()
            pa = model(enc_a["input_ids"], enc_a["attention_mask"])
            pb = model(enc_b["input_ids"], enc_b["attention_mask"])
            inv_loss = length_inv_weight * torch.mean(torch.relu(pb - pa) ** 2)
            inv_loss.backward()
            optimizer.step()

        val_preds = bundle.predict_batch(val_texts, batch_size=32) if val_texts else np.zeros_like(val_targets)
        val_rmse = float(math.sqrt(np.mean(np.square(val_preds - val_targets)))) if len(val_texts) else 0.0
        history.append({"epoch": float(ep), "train_loss": round(float(np.mean(losses)), 4), "val_rmse": round(val_rmse, 4)})

    return bundle, history
