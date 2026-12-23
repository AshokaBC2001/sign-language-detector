"""Template matcher: classification by distance to stored reference samples.

There is no training step and no fitted model. Reference feature vectors
(from the imported dataset and from your own calibration) are stored as they
are, and a live frame is classified by its distance to the nearest stored
examples of each letter. This is instance-based (non-parametric) classification.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from utils import FEATURE_LEN, FLAGS_START, HAND_LEN, INTER_START, N_LANDMARKS, build_features

SRC_EXTERNAL = 0
SRC_USER = 1

# Multiplying the features of one hand by this turns a left hand into a right hand.
_FLIP = np.ones(FEATURE_LEN, dtype=np.float32)
_FLIP[0:HAND_LEN:3] = -1.0

FINGERTIPS = [4, 8, 12, 16, 20]
TIP_WEIGHT = 2.0            # most one-handed letters differ in where the fingertips are
UPRIGHT_WEIGHT = 0.2        # how the hand is turned matters a little (for example K and P)
PALM_SCALE = 1.5            # keeps distances in the range that the distance limit in Settings is made for


def palm_view(X: np.ndarray) -> np.ndarray:
    """What single-hand matching compares, from the features of build_features.

    Every point is measured along two directions of the palm itself: across the
    knuckles, and from the wrist to the middle knuckle. That stays the same when
    the hand is tilted, turned or mirrored. The position in the image is added
    with a small weight. Depth only helps to find the palm, because MediaPipe's
    depth is too noisy to compare directly.
    """
    points = X[:, :HAND_LEN].reshape(-1, N_LANDMARKS, 3)

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)

    up = unit(points[:, 9])                                     # the wrist is at 0, 0, 0
    across = points[:, 5] - points[:, 17]
    across = unit(across - np.sum(across * up, axis=1, keepdims=True) * up)
    palm = np.stack([np.einsum("nij,nj->ni", points, across), np.einsum("nij,nj->ni", points, up)], axis=2)
    palm[:, FINGERTIPS] *= TIP_WEIGHT
    upright = points[:, :, :2] * UPRIGHT_WEIGHT
    return PALM_SCALE * np.concatenate([palm, upright], axis=2).reshape(len(X), -1).astype(np.float32)


@dataclass
class Prediction:
    """Result for one frame. label is None when nothing matches well enough."""

    label: Optional[str]
    confidence: float
    top3: List[Tuple[str, float]] = field(default_factory=list)
    distance: float = float("inf")


# ------------------------------------------------------------ file helpers
# One recorded frame before any feature maths: the hands as MediaPipe gave them
# and the image width / height. None means the frame was saved without them.
RawSample = Optional[Tuple[Sequence[np.ndarray], float]]


def _pack_raw(raw: Sequence[RawSample]) -> Dict[str, np.ndarray]:
    """Raw samples as fixed-size arrays. raw_hands is 0 where there are no raw points."""
    points = np.zeros((len(raw), 2, N_LANDMARKS, 3), dtype=np.float32)
    n_hands = np.zeros(len(raw), dtype=np.int8)
    aspect = np.ones(len(raw), dtype=np.float32)
    for i, sample in enumerate(raw):
        if sample is None:
            continue
        hands = list(sample[0])[:2]
        for j, hand in enumerate(hands):
            points[i, j] = np.asarray(hand, dtype=np.float32).reshape(N_LANDMARKS, 3)
        n_hands[i], aspect[i] = len(hands), sample[1]
    return {"raw_points": points, "raw_hands": n_hands, "raw_aspect": aspect}


def load_raw(path: Path) -> List[RawSample]:
    """Raw samples of a template file, one per template (None where not stored)."""
    with np.load(path, allow_pickle=False) as d:
        if "raw_points" not in d.files:
            return [None] * len(d["y"])
        points, n_hands, aspect = d["raw_points"], d["raw_hands"], d["raw_aspect"]
    return [([points[i, j] for j in range(n)], float(aspect[i])) if n else None
            for i, n in enumerate(n_hands.tolist())]


def save_templates(path: Path, X: np.ndarray, y: Sequence[str], src: Sequence[int],
                   sessions: Optional[Sequence[str]] = None,
                   raw: Optional[Sequence[RawSample]] = None) -> None:
    """Save reference templates to a compressed .npz file.

    raw: the hand points behind each template. With them, load_templates() can
    rebuild the features, so build_features() can change without recording again.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(y)
    if raw is not None and len(raw) != n:
        raise ValueError(f"{len(raw)} raw samples for {n} templates")
    # Write a new file and swap it in, so a crash while saving cannot damage the old one.
    tmp = path.with_name(path.stem + ".saving.npz")
    np.savez_compressed(
        tmp,
        X=np.asarray(X, dtype=np.float32),
        y=np.asarray(y, dtype="<U8"),
        src=np.asarray(src, dtype=np.int8),
        session=np.asarray(sessions if sessions is not None else [""] * n, dtype="<U32"),
        **(_pack_raw(raw) if raw is not None else {}),
    )
    os.replace(tmp, path)


def load_templates(path: Path):
    """Load templates saved by save_templates. Returns (X, y, src, session).

    Features are rebuilt from the raw hand points where the file has them.
    Older files hold features only and are returned as they are.
    """
    with np.load(path, allow_pickle=False) as d:
        X, y, src, session = d["X"], d["y"], d["src"], d["session"]
    raw = load_raw(path)
    if raw and all(sample is not None for sample in raw):
        X = np.stack([build_features(*sample) for sample in raw])
    elif X.shape[1] == FEATURE_LEN:
        for i, sample in enumerate(raw):
            if sample is not None:
                X[i] = build_features(*sample)
    return X, y, src, session


def store_recording(path: Path, letter: str, samples: Sequence[RawSample], session: str,
                    append: bool = False) -> Dict[str, int]:
    """Save recorded frames of one letter to your own templates. Returns the samples per letter.

    Earlier samples of that letter are replaced unless append is True. Other letters are kept.
    """
    X, y, sessions, raw = [], [], [], []
    if path.exists():
        X0, y0, _, sessions0 = load_templates(path)
        for row in zip(X0, y0.tolist(), sessions0.tolist(), load_raw(path)):
            if append or row[1] != letter:
                for column, value in zip((X, y, sessions, raw), row):
                    column.append(value)
    X += [build_features(*sample) for sample in samples]
    y += [letter] * len(samples)
    sessions += [session] * len(samples)
    raw += samples
    save_templates(path, np.stack(X), y, [SRC_USER] * len(y), sessions, raw)
    return {c: y.count(c) for c in sorted(set(y))}


# ----------------------------------------------------------------- matcher
class TemplateMatcher:
    """k-nearest-template matcher with per-letter scores.

    k:             how many nearest templates of a letter are averaged
    metric:        "euclidean" (default) or "cosine"
    inter_weight:  weight of the wrist-to-wrist features (how the hands sit)
    flag_weight:   weight of the hand-present flags, so a frame with one hand
                   is pushed away from two-hand templates without being excluded
    user_weight:   distances to your own templates are multiplied by this
                   (below 1 means your own samples are preferred)
    temperature:   turns letter scores into probabilities (smaller = sharper)
    reject_distance: if the best score is above this, nothing is returned
    single_hand:   for alphabets signed with one hand. Each hand is matched on its
                   own, as it is and mirrored, so either hand can sign and the
                   other one may be in the picture. Compares palm_view instead
                   of the features themselves
    """

    def __init__(self, k: int = 3, metric: str = "euclidean", inter_weight: float = 2.0,
                 flag_weight: float = 3.0, user_weight: float = 0.85,
                 temperature: float = 0.12, reject_distance: float = 1.5,
                 single_hand: bool = False):
        self.k = k
        self.metric = metric
        self.inter_weight = inter_weight
        self.flag_weight = flag_weight
        self.user_weight = user_weight
        self.temperature = temperature
        self.reject_distance = reject_distance
        self.single_hand = single_hand
        self.X = np.zeros((0, FEATURE_LEN), dtype=np.float32)
        self.y = np.array([], dtype="<U8")
        self.src = np.array([], dtype=np.int8)
        self._dirty = True

    # ----------------------------------------------------------- loading
    @classmethod
    def from_files(cls, paths: Iterable[Path], **kwargs) -> "TemplateMatcher":
        """Load every template file that exists (external dataset and/or your own)."""
        m = cls(**kwargs)
        for p in paths:
            p = Path(p)
            if p.exists():
                X, y, src, _ = load_templates(p)
                if X.shape[1] != FEATURE_LEN:
                    raise ValueError(f"{p.name} has {X.shape[1]} features, expected {FEATURE_LEN}. "
                                     "Import the dataset or record the letters again.")
                m.add(X, y, src)
        return m

    def add(self, X: np.ndarray, y: Sequence[str], src: Sequence[int]) -> None:
        self.X = np.vstack([self.X, np.asarray(X, dtype=np.float32)])
        self.y = np.concatenate([self.y, np.asarray(y, dtype="<U8")])
        self.src = np.concatenate([self.src, np.asarray(src, dtype=np.int8)])
        self._dirty = True

    @property
    def available(self) -> bool:
        return len(self.y) > 0

    @property
    def classes(self) -> List[str]:
        return sorted(set(self.y.tolist()))

    def counts(self) -> Dict[str, Tuple[int, int]]:
        """Per letter: (external templates, user templates)."""
        out = {}
        for c in self.classes:
            mask = self.y == c
            out[c] = (int(np.sum(mask & (self.src == SRC_EXTERNAL))), int(np.sum(mask & (self.src == SRC_USER))))
        return out

    # ----------------------------------------------------------- internals
    def configure(self, **kwargs) -> None:
        """Change matching options (k, metric, weights, ...) and rebuild caches."""
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise AttributeError(key)
            setattr(self, key, value)
        self._dirty = True

    def _prepare(self) -> None:
        w = np.ones(FEATURE_LEN, dtype=np.float32)
        w[INTER_START:FLAGS_START] = self.inter_weight
        w[FLAGS_START:] = self.flag_weight
        self._sqrt_w = np.sqrt(w)
        Xw = self._weighted(self.X)
        if self.metric == "cosine":
            norms = np.linalg.norm(Xw, axis=1, keepdims=True)
            Xw = Xw / np.maximum(norms, 1e-9)
        self._Xw = Xw
        self._sq_norm = np.sum(Xw * Xw, axis=1)
        self._scale = np.where(self.src == SRC_USER, self.user_weight, 1.0).astype(np.float32)
        self._classes = self.classes
        self._class_idx = [np.flatnonzero(self.y == c) for c in self._classes]
        self._dirty = False

    def _weighted(self, X: np.ndarray) -> np.ndarray:
        return palm_view(X) if self.single_hand else X * self._sqrt_w

    def _distances(self, Q: np.ndarray) -> np.ndarray:
        """Distances from each query row to every template, shape (M, N)."""
        Qw = self._weighted(Q)
        if self.metric == "cosine":
            Qw = Qw / np.maximum(np.linalg.norm(Qw, axis=1, keepdims=True), 1e-9)
            D = 1.0 - Qw @ self._Xw.T
        else:
            d2 = np.sum(Qw * Qw, axis=1, keepdims=True) - 2.0 * (Qw @ self._Xw.T) + self._sq_norm[None, :]
            D = np.sqrt(np.maximum(d2, 0.0))
        return D * self._scale[None, :]

    def class_scores(self, Q: np.ndarray) -> np.ndarray:
        """Per-letter score (mean of the k smallest distances), shape (M, n_classes)."""
        if self._dirty:
            self._prepare()
        Q = np.atleast_2d(np.asarray(Q, dtype=np.float32))
        scores = self._scores(Q)
        if self.single_hand:
            mirrored = self._scores(Q * _FLIP)
            better = mirrored.min(axis=1) < scores.min(axis=1)
            scores[better] = mirrored[better]
        return scores

    def _scores(self, Q: np.ndarray) -> np.ndarray:
        D = self._distances(Q)
        scores = np.empty((Q.shape[0], len(self._classes)), dtype=np.float32)
        for j, idx in enumerate(self._class_idx):
            sub = D[:, idx]
            kk = min(self.k, sub.shape[1])
            scores[:, j] = np.mean(np.partition(sub, kk - 1, axis=1)[:, :kk], axis=1)
        return scores

    # ---------------------------------------------------------- prediction
    def predict(self, feat: np.ndarray) -> Prediction:
        """Classify one feature vector."""
        if not self.available:
            return Prediction(None, 0.0)
        return self._to_prediction(self.class_scores(feat)[0])

    def predict_hands(self, hands: Sequence[np.ndarray], aspect: float) -> Prediction:
        """Classify the hands of one camera frame."""
        if not self.single_hand or len(hands) < 2 or not self.available:
            return self.predict(build_features(hands, aspect))
        scores = self.class_scores(np.stack([build_features([hand], aspect) for hand in hands]))
        return self._to_prediction(scores[np.argmin(scores.min(axis=1))])

    def _to_prediction(self, s: np.ndarray) -> Prediction:
        shifted = -(s - s.min()) / max(self.temperature, 1e-6)
        p = np.exp(shifted - shifted.max())
        p /= p.sum()
        order = np.argsort(-p)[:3]
        top3 = [(self._classes[i], float(p[i])) for i in order]
        best = int(order[0])
        distance = float(s[best])
        if distance > self.reject_distance:
            return Prediction(None, 0.0, top3, distance)
        return Prediction(self._classes[best], float(p[best]), top3, distance)

    def predict_labels(self, Q: np.ndarray, chunk: int = 256) -> Tuple[np.ndarray, np.ndarray]:
        """Best letter and its score for many queries (used by evaluate.py)."""
        if self._dirty:
            self._prepare()
        labels, best = [], []
        for start in range(0, len(Q), chunk):
            s = self.class_scores(Q[start:start + chunk])
            j = np.argmin(s, axis=1)
            labels.extend(self._classes[i] for i in j)
            best.extend(s[np.arange(len(j)), j])
        return np.array(labels), np.array(best, dtype=np.float32)
