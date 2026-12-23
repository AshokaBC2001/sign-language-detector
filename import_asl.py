"""Convert two public ASL datasets into reference templates.

1. ASL Now! (https://huggingface.co/datasets/sid220/asl-now-fingerspelling, MIT License)
   has one JSON file per sample: 21 MediaPipe hand points with x, y and z.
2. ASL-HG (https://data.mendeley.com/datasets/j4y5w2c8w9, CC BY 4.0) has photos of 10
   people. The app's hand tracker turns a selection of them into the same hand points.

No model is trained. The converted samples are stored as templates. J and Z are
skipped, because they are moving signs and a sample is a single frame.

Usage:
    git clone https://huggingface.co/datasets/sid220/asl-now-fingerspelling data/external/asl-now
    (download ASL-HG in your browser and put ASL_Raw_Images.zip in data/external)
    python import_asl.py
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from languages import ASL
from matcher import SRC_EXTERNAL, save_templates
from utils import EXTERNAL_DIR, N_LANDMARKS, build_features

# ASL Now! does not say how wide its images were. Of the usual shapes, 4:3
# keeps the proportions of the palm most constant between samples.
ASL_ASPECT = 4 / 3


def read_sample(path: Path) -> np.ndarray:
    """One hand as a (21, 3) array. Raises ValueError when the file is something else."""
    try:
        points = np.array([[p["x"], p["y"], p["z"]] for p in json.loads(path.read_text())], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path} is not a list of hand points") from exc
    if points.shape != (N_LANDMARKS, 3) or not np.isfinite(points).all():
        raise ValueError(f"{path} does not hold {N_LANDMARKS} hand points")
    return points


def choose_photos(names: List[str], per_person: int) -> Dict[Tuple[str, int], List[str]]:
    """Photos per (letter, person), spread evenly over each person's series.

    The files are called <letter>/P<person>_<letter>_<number>.jpg.
    """
    series = defaultdict(list)
    for name in names:
        match = re.search(r"(?:^|/)([A-Z])/P(\d+)_\1_(\d+)\.jpg$", name)
        if match and match[1] in ASL.letters:
            series[match[1], int(match[2])].append((int(match[3]), name))
    chosen = {}
    for key in sorted(series):
        photos = [name for _, name in sorted(series[key])]
        picks = np.linspace(0, len(photos) - 1, min(per_person, len(photos))).round().astype(int)
        chosen[key] = [photos[i] for i in picks]
    return chosen


def read_photos(path: Path, per_person: int):
    """Yield (letter, person, hand points or None, width / height) for the chosen photos."""
    import cv2
    import mediapipe as mp

    with zipfile.ZipFile(path) as photos, mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=1, model_complexity=1, min_detection_confidence=0.5) as hands:
        for (letter, person), names in choose_photos(photos.namelist(), per_person).items():
            for name in names:
                image = cv2.imdecode(np.frombuffer(photos.read(name), np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    yield letter, person, None, 1.0
                    continue
                found = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).multi_hand_landmarks
                points = np.array([[p.x, p.y, p.z] for p in found[0].landmark], np.float32) if found else None
                yield letter, person, points, image.shape[1] / image.shape[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=EXTERNAL_DIR / "asl-now", help="ASL Now! folder with the letter folders")
    ap.add_argument("--photos", type=Path, default=EXTERNAL_DIR / "ASL_Raw_Images.zip", help="ASL-HG photos (zip)")
    ap.add_argument("--per-person", type=int, default=20, help="ASL-HG photos per letter and person")
    ap.add_argument("--aspect", type=float, default=ASL_ASPECT, help="image width / height of ASL Now!")
    args = ap.parse_args()

    y, raw, sessions, skipped = [], [], [], 0
    for letter in ASL.letters:
        for path in sorted((args.source / letter).glob("*.json")):
            try:
                raw.append(([read_sample(path)], args.aspect))
                y.append(letter)
                sessions.append("asl-now")
            except ValueError as exc:
                skipped += 1
                print(f"Skipped: {exc}")
    if args.photos.exists():
        print("Reading photos. This takes a few minutes.")
        for letter, person, points, aspect in read_photos(args.photos, args.per_person):
            if points is None:
                skipped += 1
                continue
            raw.append(([points], aspect))
            y.append(letter)
            sessions.append(f"asl-hg-P{person}")
    for path in (args.source, args.photos):
        if not path.exists():
            print(f"Not found, so left out: {path}")
    if not y:
        raise SystemExit("No samples found. See the top of import_asl.py for where to download them.")

    X = np.stack([build_features(*sample) for sample in raw])
    save_templates(ASL.external_templates, X, y, [SRC_EXTERNAL] * len(y), sessions, raw)
    print(f"Saved {len(y)} templates to {ASL.external_templates} ({skipped} files or photos skipped)")
    print("Templates per letter:", {c: y.count(c) for c in ASL.letters})


if __name__ == "__main__":
    main()
