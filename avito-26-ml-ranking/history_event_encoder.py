from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

EMBED_DIM = 128


class HistoryEventCandidateEncoder(nn.Module):
    """Frozen pretrained encoder-decoder that returns candidate query states.

    The encoder builds causal history memory. The decoder processes historical
    query tokens and candidate queries with gated self-attention, gated cross-
    attention and SwiGLU blocks. Candidates see all history query tokens and only
    themselves among candidates, preserving permutation equivariance.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        from pretrain_history_events import HistoryEventTypeModel

        required = ("n_classes", "d_model", "encoder_layers", "decoder_layers", "heads", "max_len", "dropout")
        missing = [k for k in required if k not in config]
        if missing:
            raise ValueError(f"history_event_model_config missing keys: {missing}")
        arch = config.get("architecture", HistoryEventTypeModel.ARCHITECTURE)
        if arch != HistoryEventTypeModel.ARCHITECTURE:
            raise ValueError(
                f"Incompatible history event architecture {arch!r}; expected {HistoryEventTypeModel.ARCHITECTURE!r}"
            )
        self.max_len = int(config["max_len"])
        self.embedding_dim = int(config["d_model"])
        self.embedding_scale = float(config.get("embedding_scale", 1.0 / 64.0))
        if not math.isclose(self.embedding_scale, 1.0 / 64.0, rel_tol=0.0, abs_tol=1e-10):
            raise ValueError(
                "HistoryEventTypeModel expects raw int8 embedding values scaled by 1/64; "
                f"checkpoint config says embedding_scale={self.embedding_scale}"
            )
        self.type_values = tuple(int(x) for x in config.get("type_values", ()))
        self.backbone = HistoryEventTypeModel(
            n_classes=int(config["n_classes"]),
            d_model=self.embedding_dim,
            layers=int(config.get("layers", config["encoder_layers"])),
            encoder_layers=int(config["encoder_layers"]),
            decoder_layers=int(config["decoder_layers"]),
            heads=int(config["heads"]),
            max_len=self.max_len,
            dropout=float(config["dropout"]),
            shared_query=bool(config.get("shared_query", False)),
        )
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    @staticmethod
    def config_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
        from pretrain_history_events import HistoryEventTypeModel

        cfg = checkpoint.get("config")
        if not isinstance(cfg, dict):
            raise ValueError("Pretrained history-event checkpoint has no config dictionary")
        type_values = checkpoint.get("type_values")
        if type_values is None:
            raise ValueError("Pretrained history-event checkpoint has no type_values")
        values = [int(x) for x in type_values]
        if len(values) < 2:
            raise ValueError(f"Expected at least 2 event classes, got {values}")
        n_classes = int(cfg.get("n_classes", len(values)))
        if n_classes != len(values):
            raise ValueError(
                f"Checkpoint config n_classes={n_classes}, but type_values has {len(values)} entries"
            )
        architecture = cfg.get("architecture")
        if architecture != HistoryEventTypeModel.ARCHITECTURE:
            raise ValueError(
                "This checkpoint is not the gated RoPE encoder-decoder with extension_type (v5_ext). Retrain the "
                "encoder-decoder version (optionally warm-start with --init-checkpoint old_best.pt) "
                "before online integration."
            )
        scale = float(cfg.get("embedding_scale", 1.0 / 64.0))
        if not math.isclose(scale, 1.0 / 64.0, rel_tol=0.0, abs_tol=1e-10):
            raise ValueError(f"Unsupported history embedding scale: {scale}; expected 1/64")
        return {
            "n_classes": n_classes,
            "d_model": int(cfg["d_model"]),
            "layers": int(cfg.get("layers", cfg["encoder_layers"])),
            "encoder_layers": int(cfg["encoder_layers"]),
            "decoder_layers": int(cfg["decoder_layers"]),
            "heads": int(cfg["heads"]),
            "max_len": int(cfg["max_len"]),
            "dropout": float(cfg["dropout"]),
            "embedding_scale": scale,
            "architecture": architecture,
            "type_values": values,
            "shared_query": bool(cfg.get("shared_query", False)),
            "label": str(cfg.get("label", "event_type")),
        }

    def load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        payload_cfg = self.config_from_checkpoint(checkpoint)
        # Explicit compatibility checks; state_dict key/shape compatibility alone
        # cannot verify event-type class ordering or embedding scale.
        checks = {
            "n_classes": self.backbone.n_classes,
            "d_model": self.backbone.d_model,
            "layers": len(self.backbone.encoder.layers),
            "encoder_layers": len(self.backbone.encoder.layers),
            "decoder_layers": len(self.backbone.decoder.layers),
            "heads": self.backbone.encoder.layers[0].self_attn.num_heads,
            "max_len": self.backbone.max_len,
            "dropout": float(self.backbone.encoder.layers[0].self_attn.dropout),
            "embedding_scale": self.embedding_scale,
            "architecture": self.backbone.ARCHITECTURE,
            "shared_query": self.backbone.shared_query,
        }
        for key, expected in checks.items():
            if payload_cfg.get(key) != expected:
                raise ValueError(f"History checkpoint mismatch for {key}: {payload_cfg.get(key)!r} != {expected!r}")
        if self.type_values and tuple(payload_cfg["type_values"]) != self.type_values:
            raise ValueError("History checkpoint event-type class ordering changed")
        state = checkpoint.get("model")
        if not isinstance(state, dict):
            raise ValueError("Pretrained history-event checkpoint has no 'model' state_dict")
        self.backbone.load_state_dict(state, strict=True)
        self.type_values = tuple(payload_cfg["type_values"])
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    @staticmethod
    def _chronological(x: torch.Tensor, lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        # Source is newest-first, valid data occupies [0, length). Keep the most
        # recent max_len and reverse only that valid prefix, not batch padding.
        x = x[:, :max_len]
        lens = lengths.clamp(max=max_len)
        steps = torch.arange(x.shape[1], device=x.device)[None, :]
        idx = (lens[:, None] - 1 - steps).clamp_min(0)
        gather_idx = idx.view(*idx.shape, *([1] * (x.ndim - 2))).expand(-1, -1, *x.shape[2:])
        return x.gather(1, gather_idx)

    def forward(
        self,
        *,
        history_vecs: torch.Tensor,
        history_categories: torch.Tensor,
        history_events: torch.Tensor,
        history_sources: torch.Tensor,
        history_mask: torch.Tensor,
        history_embedding_present: torch.Tensor,
        candidate_vecs: torch.Tensor,
        candidate_categories: torch.Tensor,
        candidate_mask: torch.Tensor,
        candidate_embedding_present: torch.Tensor,
        history_extension_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.backbone.shared_query:
            raise ValueError("This checkpoint was pretrained with --target category (shared query, feed-level); use "
                             "HistoryFeedEncoder / extract_feed_embeddings.py, not the candidate-conditioned encoder")
        if history_embedding_present.shape != history_mask.shape:
            raise ValueError("history_embedding_present must match history_mask")
        if candidate_embedding_present.shape != candidate_mask.shape:
            raise ValueError("candidate_embedding_present must match candidate_mask")
        if candidate_vecs.shape[:2] != candidate_mask.shape:
            raise ValueError("candidate_vecs and candidate_mask dimensions disagree")

        lengths = history_mask.long().sum(dim=1).clamp(max=self.max_len)
        h_vec = self._chronological(history_vecs, lengths, self.max_len).float() * self.embedding_scale
        h_cat = self._chronological(history_categories, lengths, self.max_len).long()
        h_evt = self._chronological(history_events, lengths, self.max_len).long()
        h_src = self._chronological(history_sources, lengths, self.max_len).long()
        h_present = self._chronological(history_embedding_present, lengths, self.max_len).bool()
        h_ext = (None if history_extension_type is None
                 else self._chronological(history_extension_type, lengths, self.max_len).long())
        c_vec = candidate_vecs.float() * self.embedding_scale
        c_cat = candidate_categories.long()
        c_present = candidate_embedding_present.bool()
        # The pretrained module is frozen and stays in eval mode even when the
        # enclosing ranker is switched to train(); no graph is retained here.
        self.backbone.eval()
        with torch.no_grad():
            z = self.backbone.predict_candidate_embeddings(
                h_vec, h_cat, h_evt, h_src, h_present, lengths,
                c_vec, c_cat, c_present,
                candidate_mask=candidate_mask, history_ext=h_ext,
            )
        return z * candidate_mask.unsqueeze(-1).to(z.dtype)


class HistoryFeedEncoder(HistoryEventCandidateEncoder):
    """Frozen feed-level encoder (checkpoint of ``pretrain_history_events.py --target category``).

    One embedding per feed: the decoder state of the shared query (no candidate / target information) placed after the whole
    history, i.e. the state that predicts the category of the user's next event, plus that predicted category distribution.
    """

    def __init__(self, config: dict[str, Any]):
        if not bool(config.get("shared_query", False)):
            raise ValueError("HistoryFeedEncoder needs a checkpoint pretrained with --target category (config['shared_query'])")
        super().__init__(config)

    def forward(  # type: ignore[override]
        self,
        *,
        history_vecs: torch.Tensor,
        history_categories: torch.Tensor,
        history_events: torch.Tensor,
        history_sources: torch.Tensor,
        history_mask: torch.Tensor,
        history_embedding_present: torch.Tensor,
        history_extension_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """History arrays are newest-first like the ranker/extractor batches. Returns (z [B,D], logits [B,n_classes])."""
        if history_embedding_present.shape != history_mask.shape:
            raise ValueError("history_embedding_present must match history_mask")
        lengths = history_mask.long().sum(dim=1).clamp(max=self.max_len)
        h_vec = self._chronological(history_vecs, lengths, self.max_len).float() * self.embedding_scale
        h_cat = self._chronological(history_categories, lengths, self.max_len).long()
        h_evt = self._chronological(history_events, lengths, self.max_len).long()
        h_src = self._chronological(history_sources, lengths, self.max_len).long()
        h_present = self._chronological(history_embedding_present, lengths, self.max_len).bool()
        h_ext = (None if history_extension_type is None
                 else self._chronological(history_extension_type, lengths, self.max_len).long())
        self.backbone.eval()
        with torch.no_grad():
            z, logits = self.backbone.predict_feed(h_vec, h_cat, h_evt, h_src, h_present, lengths, history_ext=h_ext)
        return z, logits
