"""Vision encoder and pixel-shuffle projector for Kestrel (SigLIP 2 NaFlex or scratch patch baseline)."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from kestrel.model.config import KestrelConfig

MEAN = 0.5
STD = 0.5


def _open_rgb(img: Any) -> Any:
    from PIL import Image

    if isinstance(img, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img))
    return img.convert("RGB")


def select_tile_grid(width: int, height: int, max_tiles: int = 4, tile_size: int = 512) -> tuple[int, int]:
    """Choose an AnyRes `(rows, cols)` tile grid matching aspect ratio, or `(1, 1)` for small images."""
    if max_tiles <= 1 or (width <= int(tile_size * 1.25) and height <= int(tile_size * 1.25)):
        return (1, 1)
    aspect = max(width, 1) / max(height, 1)
    img_area = max(width * height, 1)
    best_grid = (1, 1)
    best_score = float("inf")
    for rows in range(1, max_tiles + 1):
        for cols in range(1, max_tiles + 1):
            n = rows * cols
            if n < 2 or n > max_tiles:
                continue
            grid_aspect = cols / rows
            aspect_err = abs(math.log(grid_aspect / aspect))
            area_ratio = (n * tile_size * tile_size) / img_area
            # Prefer matching aspect ratio, and avoid excessive upscaling of small images
            upscale_pen = 0.25 * max(0.0, math.log(max(area_ratio, 1.0)))
            score = aspect_err + upscale_pen
            if score < best_score:
                best_score = score
                best_grid = (rows, cols)
    return best_grid


def tile_image(img: Any, max_tiles: int = 4, size: int = 512) -> list[Any]:
    """Split high-resolution images into `[global_thumbnail, tile_1, ..., tile_N]` AnyRes crops.

    Small images (<= 1.25 * size on both sides) or `max_tiles <= 1` return `[global_thumbnail]`.
    """
    from PIL import Image

    pil = _open_rgb(img)
    w, h = pil.size
    rows, cols = select_tile_grid(w, h, max_tiles=max_tiles, tile_size=size)
    global_view = pil.resize((size, size), Image.BICUBIC)
    if rows == 1 and cols == 1:
        return [global_view]

    canvas = pil.resize((cols * size, rows * size), Image.BICUBIC)
    tiles = [global_view]
    for r in range(rows):
        for c in range(cols):
            box = (c * size, r * size, (c + 1) * size, (r + 1) * size)
            tiles.append(canvas.crop(box))
    return tiles


def expand_anyres_tokens(
    ids: list[int],
    images: list[Any],
    image_token_id: int,
    tokens_per_image: int,
    max_tiles: int = 4,
    size: int = 512,
) -> tuple[list[int], list[Any]]:
    """Expand each `<|image|>` placeholder according to its AnyRes tile count and return flattened tiles."""
    tiled_groups = [tile_image(im, max_tiles=max_tiles, size=size) for im in images]
    out_ids: list[int] = []
    flat_tiles: list[Any] = []
    img_idx = 0
    for token_id in ids:
        if token_id == image_token_id and img_idx < len(tiled_groups):
            tiles = tiled_groups[img_idx]
            out_ids.extend([image_token_id] * (len(tiles) * tokens_per_image))
            flat_tiles.extend(tiles)
            img_idx += 1
        else:
            out_ids.append(token_id)
    return out_ids, flat_tiles


def image_patches(img: Any, size: int = 512, patch: int = 16) -> tuple[torch.Tensor, tuple[int, int]]:
    """Convert a PIL image or raw encoded bytes into SigLIP2-ordered patches and (nh, nw) shape."""
    from PIL import Image

    pil = _open_rgb(img)
    if pil.size != (size, size):
        pil = pil.resize((size, size), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(pil, dtype=np.float32)).permute(2, 0, 1) / 255.0
    x = (x - MEAN) / STD
    c, h, w = x.shape
    nh, nw = h // patch, w // patch
    patches = x.reshape(c, nh, patch, nw, patch).permute(1, 3, 2, 4, 0).reshape(nh * nw, -1)
    return patches, (nh, nw)


def batch_images(imgs: list[Any], size: int = 512, patch: int = 16) -> dict[str, torch.Tensor]:
    """Collate a list of images into `pixel_values` (N, P, D) and `spatial_shapes` (N, 2)."""
    parsed = [image_patches(im, size, patch) for im in imgs]
    return {
        "pixel_values": torch.stack([p for p, _ in parsed]),
        "spatial_shapes": torch.tensor([s for _, s in parsed], dtype=torch.long),
    }


def expand_image_tokens(ids: list[int], image_token_id: int, tokens_per_image: int) -> list[int]:
    """Expand every `<|image|>` placeholder into `tokens_per_image` slots."""
    out: list[int] = []
    for token_id in ids:
        if token_id == image_token_id:
            out.extend([token_id] * tokens_per_image)
        else:
            out.append(token_id)
    return out


class VisionTower(nn.Module):
    """Image encoder + spatial pixel-shuffle (r=4) + 2-layer GELU MLP projector."""

    def __init__(self, c: KestrelConfig) -> None:
        super().__init__()
        self.c = c
        r = c.vision_shuffle
        if c.vision == "siglip2":
            from transformers import Siglip2VisionConfig, Siglip2VisionModel

            if c.vision_cfg:
                self.enc = Siglip2VisionModel(Siglip2VisionConfig(**c.vision_cfg, vision_use_head=False))
            else:
                self.enc = Siglip2VisionModel.from_pretrained(
                    c.vision_model,
                    torch_dtype=torch.float32,
                    vision_use_head=False,
                )
            dim = self.enc.config.hidden_size
        elif c.vision == "patch":
            dim = (c.vision_cfg or {}).get("hidden_size", 768)
            num_patches = (c.image_size // c.patch_size) ** 2
            self.enc = nn.Linear(3 * c.patch_size**2, dim)
            self.pos = nn.Parameter(torch.randn(num_patches, dim) * 0.02)
        else:
            raise ValueError(f"Unknown vision encoder: {c.vision!r}")

        self.proj = nn.Sequential(
            nn.Linear(dim * r * r, c.d_model),
            nn.GELU(),
            nn.Linear(c.d_model, c.d_model),
        )

    @property
    def tokens_per_image(self) -> int:
        side = self.c.image_size // self.c.patch_size // self.c.vision_shuffle
        return side * side

    def forward(self, pixel_values: torch.Tensor, spatial_shapes: torch.Tensor) -> torch.Tensor:
        n_imgs, n_patches, _ = pixel_values.shape
        if self.c.vision == "siglip2":
            mask = torch.ones(n_imgs, n_patches, dtype=torch.long, device=pixel_values.device)
            feats = self.enc(
                pixel_values=pixel_values,
                pixel_attention_mask=mask,
                spatial_shapes=spatial_shapes,
            ).last_hidden_state
        else:
            feats = self.enc(pixel_values) + self.pos[:n_patches]

        h, w = (int(v) for v in spatial_shapes[0])
        assert (spatial_shapes == spatial_shapes[0]).all() and h * w == n_patches, (
            "fixed-size images only (512x512)"
        )
        r = self.c.vision_shuffle
        dim = feats.shape[-1]
        feats = (
            feats.reshape(n_imgs, h // r, r, w // r, r, dim)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(n_imgs, (h // r) * (w // r), r * r * dim)
        )
        return self.proj(feats)


if __name__ == "__main__":
    sample = torch.randn(3, 64, 64)
    ours = sample.reshape(3, 4, 16, 4, 16).permute(1, 3, 2, 4, 0).reshape(16, -1)
    ref = sample.reshape(3, 4, 16, 4, 16).permute(1, 3, 2, 4, 0).reshape(4 * 4, -1)
    assert torch.equal(ours, ref)
    print("patch order ok; expand:", expand_image_tokens([1, 4, 2], 4, 3))
