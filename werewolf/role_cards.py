"""Image-only classifiers and budgeted perturbations for the card minigame."""

import math
from pathlib import Path

import numpy as np
from PIL import Image


ROLE_NAMES = {"seer": "预言家", "villager": "平民", "witch": "女巫", "wolf": "狼人"}
ROLES = tuple(ROLE_NAMES)
CARD_SIZE = 64
THUMBNAIL_SIZE = 16
DEFAULT_NOISE_LIMIT = 500.0
_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "BILINEAR", 2)

# A card must resemble a supported template before using its learned policy.
_MAX_TEMPLATE_MSE = 650.0
_MIN_DISTANCE_GAP = 250.0
_FIXED_POLICIES = ("legacy", "lighten", "darken", "desaturate")
_TARGET_POLICIES = ("rgb", "gray", "palette")


def resize_rgb(card, size):
    return np.array(Image.fromarray(card).resize((size, size), _RESAMPLE))


def pixel_mse(original, output):
    delta = output.astype(np.float32) - original
    return float(np.mean(delta * delta, dtype=np.float64))


def budgeted_image(card, delta, limit):
    """Measure the quantized, clipped PNG pixels against the original RGB pixels."""
    power = float(np.mean(delta.astype(np.float64) ** 2))
    if limit <= 0 or power == 0:
        return card
    scale = min(1.0, math.sqrt(limit / power))
    # Truncation towards zero and clipping both decrease absolute differences.
    steps = np.trunc(delta * scale).astype(np.int16)
    output = np.clip(card.astype(np.int16) + steps, 0, 255).astype(np.uint8)
    return output if pixel_mse(card, output) <= limit else card


def legacy_delta(card, limit, ratio, rng):
    amplitude = min(20, max(1, int(math.sqrt(min(limit, DEFAULT_NOISE_LIMIT) * ratio * 3))))
    return rng.integers(-amplitude, amplitude + 1, size=card.shape, dtype=np.int16)


def noise_policies(role):
    return _FIXED_POLICIES + tuple(
        f"{kind}:{target}" for kind in _TARGET_POLICIES for target in ROLES if target != role
    )


class CardTemplates:
    def __init__(self, templates, policies):
        if templates.shape != (len(ROLES), CARD_SIZE, CARD_SIZE, 3) or templates.dtype != np.uint8:
            raise ValueError("Unexpected card template shape or dtype")
        if len(policies) != len(ROLES) or any(
            policy not in noise_policies(role) for role, policy in zip(ROLES, policies)
        ):
            raise ValueError("Unknown card noise policy")
        self.templates = dict(zip(ROLES, templates))
        self.policies = dict(zip(ROLES, policies))
        self._thumbnails = np.array(
            [resize_rgb(template, THUMBNAIL_SIZE) for template in templates], dtype=np.float32
        )

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as artifact:
            if artifact["version"].item() != 1:
                raise ValueError("Unsupported card template version")
            return cls(artifact["templates"], artifact["policies"].tolist())

    def classify(self, card):
        thumb = resize_rgb(card, THUMBNAIL_SIZE).astype(np.float32)
        distances = np.mean((self._thumbnails - thumb) ** 2, axis=(1, 2, 3))
        best, runner_up = np.argsort(distances)[:2]
        if distances[best] <= _MAX_TEMPLATE_MSE and distances[runner_up] - distances[best] >= _MIN_DISTANCE_GAP:
            return ROLES[best]
        return None

    def apply_policy(self, card, policy, limit, rng):
        if policy == "legacy":
            return budgeted_image(card, legacy_delta(card, limit, 0.60, rng), limit)
        pixels = card.astype(np.float32)
        if policy == "lighten":
            delta = 255 - pixels
        elif policy == "darken":
            delta = -pixels
        elif policy == "desaturate":
            delta = pixels.mean(axis=2, keepdims=True) - pixels
        else:
            kind, target = policy.split(":")
            height, width = card.shape[:2]
            template = self.templates[target]
            if card.shape != template.shape:
                template = np.array(Image.fromarray(template).resize((width, height), _RESAMPLE))
            delta = template.astype(np.float32) - pixels
            if kind == "gray":
                delta = np.broadcast_to(delta.mean(axis=2, keepdims=True), card.shape)
            elif kind == "palette":
                delta = np.broadcast_to(delta.mean(axis=(0, 1), keepdims=True), card.shape)
        return budgeted_image(card, delta, limit * 0.98)


def add_card_noise(card, limit, retry, templates, rng):
    if not math.isfinite(limit) or limit <= 0:
        return card, "unchanged"
    limit = min(limit, DEFAULT_NOISE_LIMIT)
    role = templates.classify(card) if templates is not None and not retry else None
    if role is not None:
        policy = templates.policies[role]
        return templates.apply_policy(card, policy, limit, rng), policy
    ratio = 0.10 if retry else 0.60
    output = budgeted_image(card, legacy_delta(card, limit, ratio, rng), limit)
    return output, "retry" if retry else "legacy"
