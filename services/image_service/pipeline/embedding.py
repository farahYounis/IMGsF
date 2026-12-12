from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, cast

import numpy as np
import open_clip
import torch
from PIL import Image

from services.image_service.core.config import settings


class _ClipModel(Protocol):
    def encode_image(self, image: torch.Tensor) -> torch.Tensor: ...
    def encode_text(self, text: torch.Tensor) -> torch.Tensor: ...


@dataclass
class Embedder:
    model: _ClipModel
    preprocess: Callable[[Image.Image], torch.Tensor]
    tokenizer: Callable[[list[str]], torch.Tensor]
    dim: int
    device: str
    dtype: torch.dtype


@lru_cache(maxsize=None)
def get_embedder(domain: str | None = None) -> Embedder:
    cfg = settings.embedding_for(domain)
    device = settings.DEVICE
    dtype = torch.float16 if device == "cuda" else torch.float32

    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg.model_name, pretrained=cfg.pretrained or None
    )
    loaded = cast(_ClipModel, model.to(device=device, dtype=dtype).eval())
    preprocess_fn = cast(Callable[[Image.Image], torch.Tensor], preprocess)
    tokenizer = open_clip.get_tokenizer(cfg.model_name)
    return Embedder(loaded, preprocess_fn, tokenizer, cfg.dim, device, dtype)


@torch.inference_mode()
def embed_images(images: list[Image.Image], domain: str | None = None) -> np.ndarray:
    """Return (N, dim) float32 array of L2-normalized image embeddings."""
    if not images:
        return np.empty((0, settings.embedding_for(domain).dim), dtype=np.float32)

    emb = get_embedder(domain)
    out = []
    for i in range(0, len(images), settings.INDEX_BATCH_SIZE):
        batch = torch.stack([emb.preprocess(img.convert("RGB")) for img in images[i:i + settings.INDEX_BATCH_SIZE]])
        feats = emb.model.encode_image(batch.to(emb.device, emb.dtype))
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        out.append(feats.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def embed_image(img: Image.Image, domain: str | None = None) -> np.ndarray:
    return embed_images([img], domain)[0]


@torch.inference_mode()
def embed_texts(texts: list[str], domain: str | None = None) -> np.ndarray:
    """Text embeddings in the same space (used later for zero-shot tags / text search)."""
    if not texts:
        return np.empty((0, settings.embedding_for(domain).dim), dtype=np.float32)

    emb = get_embedder(domain)
    tokens = emb.tokenizer(texts).to(emb.device)
    feats = emb.model.encode_text(tokens)
    return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy().astype(np.float32)