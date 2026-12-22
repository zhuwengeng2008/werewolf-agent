"""Fit portable templates and select a noise policy using held-out development cards."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from role_cards import (
    CARD_SIZE, ROLES, CardTemplates, add_card_noise, budgeted_image, noise_policies,
    pixel_mse, resize_rgb,
)

ALIASES = {"villa": "villager", "werewolf": "wolf"}
RESAMPLE = getattr(Image, "Resampling", Image).BILINEAR


def read_cards(directory):
    images, labels, names = [], [], []
    hashes = {}
    for path in sorted(directory.rglob("*.png")):
        label = path.stem.split("_", 1)[0].lower()
        label = ALIASES.get(label, label)
        if label not in ROLES:
            continue
        with Image.open(path) as image:
            card = resize_rgb(np.array(image.convert("RGB")), CARD_SIZE)
        digest = sha256(card.tobytes()).hexdigest()
        if digest in hashes:
            if hashes[digest] != label:
                raise ValueError(f"Conflicting labels for identical card: {path}")
            continue
        hashes[digest] = label
        images.append(card)
        labels.append(label)
        names.append(path.name)
    if any(labels.count(role) < 10 for role in ROLES):
        raise ValueError("Expected at least 10 distinct labeled images per role")
    return np.array(images), np.array(labels), np.array(names)


def grayscale(cards):
    return np.asarray([
        np.array(Image.fromarray(card).convert("L").resize((16, 16), RESAMPLE)).ravel() / 255
        for card in cards
    ])


def histogram(cards):
    return np.asarray([
        np.concatenate([np.bincount((card[:, :, c] // 32).ravel(), minlength=8) for c in range(3)])
        / (card.shape[0] * card.shape[1])
        for card in cards
    ], dtype=np.float32)


def train_baselines(cards, labels):
    """Reproduce the uploaded training recipes on the same split."""
    forest = RandomForestClassifier(n_estimators=100, random_state=42).fit(histogram(cards), labels)
    rng = np.random.RandomState(42)
    selected = []
    for role in ROLES:
        positions = np.flatnonzero(labels == role)
        selected.extend(rng.choice(positions, size=max(1, int(0.60 * len(positions))), replace=False))
    indices = sorted(selected)
    svm = SVC(kernel="linear", C=0.02, random_state=42).fit(grayscale(cards[indices]), labels[indices])
    return forest, svm


def template_pixels(cards, labels):
    return np.stack([np.rint(np.median(cards[labels == role], axis=0)).astype(np.uint8) for role in ROLES])


def predict_baselines(baselines, images):
    forest, svm = baselines
    return {"classroom_rf_retrained": forest.predict(histogram(images)),
            "agent_svm_retrained": svm.predict(grayscale(images))}


def select_policies(cards, labels, fit_ids, development_ids):
    train = cards[fit_ids]
    baseline = train_baselines(train, labels[fit_ids])
    model = CardTemplates(template_pixels(train, labels[fit_ids]), ["legacy"] * len(ROLES))
    chosen = []
    for role in ROLES:
        image_ids = development_ids[labels[development_ids] == role]
        clean = predict_baselines(baseline, cards[image_ids])
        best_score = (-1, float("-inf"))
        best_policy = "legacy"
        for policy in noise_policies(role):
            images = [
                model.apply_policy(cards[index], policy, 500.0, np.random.default_rng(int(index)))
                for index in image_ids
            ]
            predicted = predict_baselines(baseline, images)
            flips = sum(int(np.count_nonzero((clean[name] == role) & (values != role)))
                        for name, values in predicted.items())
            mean_mse = float(np.mean([pixel_mse(cards[index], noisy) for index, noisy in zip(image_ids, images)]))
            score = (flips, -mean_mse) if flips else (0, 0)
            if score > best_score:
                best_policy, best_score = policy, score
        chosen.append(best_policy)
    return chosen


def sparse_classroom(card, rng):
    """The student's sparse pattern, with the largest allowed homework settings."""
    height, width = card.shape[:2]
    grid = np.arange(height * width).reshape(height, width)[::2, ::2].ravel()
    indices = rng.choice(grid, size=int(height * width * 0.10), replace=False)
    delta = np.zeros((height * width, 3), dtype=np.int16)
    delta[indices] = rng.integers(-35, 36, size=(len(indices), 3))
    return budgeted_image(card, delta.reshape(card.shape), 500.0)


def smooth_noise(card, rng):
    pixels = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    delta = resize_rgb(pixels, CARD_SIZE).astype(np.float32) - 127.5
    return budgeted_image(card, delta, 500.0)


def evaluate(model, baselines, images, labels):
    clean = predict_baselines(baselines, images)
    strategies = {
        "student_sparse": [],
        "stock_random": [],
        "smooth_noise": [],
        "learned_noise": [],
        "learned_at_student_mse": [],
        "learned_at_stock_mse": [],
    }
    # Paired seeds give each stochastic baseline three chances on each card.
    for index, card in enumerate(images):
        for trial in range(3):
            seed = index * 3 + trial + 202611
            sparse = sparse_classroom(card, np.random.default_rng(seed))
            stock = add_card_noise(card, 500.0, False, None, np.random.default_rng(seed))[0]
            strategies["student_sparse"].append(sparse)
            strategies["stock_random"].append(stock)
            strategies["smooth_noise"].append(smooth_noise(card, np.random.default_rng(seed)))
            for name, limit in (
                ("learned_noise", 500.0),
                ("learned_at_student_mse", pixel_mse(card, sparse)),
                ("learned_at_stock_mse", pixel_mse(card, stock)),
            ):
                strategies[name].append(add_card_noise(card, limit, False, model, np.random.default_rng(seed))[0])
    results = {}
    targets = np.repeat(labels, 3)
    reference = np.repeat(images, 3, axis=0)
    for name, batch in {"clean": images, **strategies}.items():
        true = labels if name == "clean" else targets
        comparable = images if name == "clean" else reference
        mse = [pixel_mse(card, variant) for card, variant in zip(comparable, batch)]
        predictions = predict_baselines(baselines, batch)
        predictions["new_template"] = np.array([model.classify(card) or "" for card in batch])
        predictions["uploaded_constant_seer"] = np.full(len(batch), "seer")
        summary = {"samples": len(batch), "mean_mse": round(float(np.mean(mse)), 4),
                   "max_mse": round(max(mse), 4), "scores": {}}
        for classifier, predicted in predictions.items():
            known_clean = clean.get(classifier)
            flips = None
            if name != "clean" and known_clean is not None:
                flips = int(np.count_nonzero((np.repeat(known_clean, 3) == true) & (predicted != true)))
            summary["scores"][classifier] = {
                "correct": int(np.count_nonzero(predicted == true)),
                "correct_to_wrong": flips,
                "correct_per_role": {
                    role: int(np.count_nonzero((true == role) & (predicted == role))) for role in ROLES
                },
            }
        results[name] = summary
    return results


def check_release(results):
    compared = ("classroom_rf_retrained", "agent_svm_retrained")
    for name, condition in results.items():
        scores = condition["scores"]
        if condition["max_mse"] > 500 or any(
            scores["new_template"]["correct"] < scores[baseline]["correct"] for baseline in compared
        ):
            raise ValueError(f"Recognition or MSE below release requirements: {name}")
    for candidate, reference in (
        ("learned_noise", "student_sparse"),
        ("learned_noise", "stock_random"),
        ("learned_at_student_mse", "student_sparse"),
        ("learned_at_stock_mse", "stock_random"),
    ):
        for baseline in compared:
            new = results[candidate]["scores"][baseline]["correct_to_wrong"]
            old = results[reference]["scores"][baseline]["correct_to_wrong"]
            if new < old:
                raise ValueError(f"Noise flips below baseline: {candidate}, {reference}, {baseline}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("card_templates.npz"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cards, labels, names = read_cards(args.train_dir)
    train_ids, test_ids = train_test_split(
        np.arange(len(labels)), test_size=0.30, random_state=621719, stratify=labels,
    )
    fit_ids, development_ids = train_test_split(
        train_ids, test_size=0.28, random_state=202611, stratify=labels[train_ids],
    )
    policies = select_policies(cards, labels, fit_ids, development_ids)
    templates = template_pixels(cards[train_ids], labels[train_ids])
    model = CardTemplates(templates, policies)
    report = {
        "unique_images": len(labels),
        "fit_images": len(fit_ids),
        "policy_validation_images": len(development_ids),
        "holdout_images": len(test_ids),
        "holdout_names": sorted(names[test_ids].tolist()),
        "holdout_counts_per_role": {role: int(np.count_nonzero(labels[test_ids] == role)) for role in ROLES},
        "policy_by_role": dict(zip(ROLES, policies)),
        "conditions": evaluate(model, train_baselines(cards[train_ids], labels[train_ids]), cards[test_ids], labels[test_ids]),
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    check_release(report["conditions"])
    np.savez_compressed(args.output, templates=templates, policies=np.array(policies), version=1)
    print(f"Saved {args.output} after {len(test_ids)} held-out cards passed the comparison.")


if __name__ == "__main__":
    main()
