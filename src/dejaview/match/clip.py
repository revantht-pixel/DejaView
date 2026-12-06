"""CLIP image embeddings (open_clip ViT-B-32) for sketch ↔ keyframe similarity."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"


def enabled() -> bool:
    return os.environ.get("DEJAVIEW_NO_CLIP") != "1"


@lru_cache(maxsize=1)
def _load():
    import open_clip
    import torch

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device=dev)
    model.eval()
    return model, preprocess, dev


def embed_images(paths: list[str]) -> np.ndarray:
    """(n, d) L2-normalised embeddings; rows of zeros for unreadable images."""
    import torch
    from PIL import Image

    model, pre, dev = _load()
    out = []
    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            out.append(None)
            continue
        with torch.no_grad():
            e = model.encode_image(pre(img).unsqueeze(0).to(dev)).float().cpu().numpy()[0]
        out.append(e / (np.linalg.norm(e) + 1e-9))
    d = next((len(e) for e in out if e is not None), 512)
    return np.stack([e if e is not None else np.zeros(d) for e in out]) if out else np.zeros((0, d))


def similarity(take_keyframes: list[str | None], panel_images: list[str | None]) -> np.ndarray | None:
    """(n_takes, n_panels) cosine similarity, or None if CLIP is off / images are missing."""
    if not enabled() or not take_keyframes or not panel_images:
        return None
    if any(p is None for p in panel_images) or any(k is None for k in take_keyframes):
        return None
    try:
        T = embed_images(take_keyframes)
        P = embed_images(panel_images)
    except Exception:
        return None
    return T @ P.T
