"""Tests that need no webcam and no window.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import calibrate
import import_asl
from languages import ASL, BSL, LANGUAGES
from logic import HoldToAdd, PracticeSession, Recorder, Settings, Smoother
from matcher import (palm_view, SRC_EXTERNAL, SRC_USER, Prediction, TemplateMatcher, load_raw, load_templates, save_templates,
                     store_recording)
from utils import (FEATURE_LEN, FLAGS_START, HAND_LEN, INTER_START, LETTERS,
                   build_features, chart_cell, mirror_hands)

RNG = np.random.default_rng(0)


def random_hand() -> np.ndarray:
    """A made-up hand in MediaPipe-like coordinates."""
    base = RNG.uniform(-0.1, 0.1, size=(21, 3)).astype(np.float32)
    base[0] = 0
    return base + np.array([0.5, 0.5, 0.0], dtype=np.float32)


# --------------------------------------------------------------- features
def test_feature_length_for_zero_one_two_hands():
    assert FEATURE_LEN == 132
    zero = build_features([])
    assert zero.shape == (FEATURE_LEN,) and not zero.any()
    one = build_features([random_hand()])
    assert one.shape == (FEATURE_LEN,)
    assert one[FLAGS_START] == 1 and one[FLAGS_START + 1] == 0
    assert not one[HAND_LEN:2 * HAND_LEN].any()          # second hand slot is empty
    two = build_features([random_hand(), random_hand()])
    assert two[FLAGS_START] == 1 and two[FLAGS_START + 1] == 1


def test_wrist_relative_and_scaled():
    f = build_features([random_hand()])
    assert np.allclose(f[:3], 0)                           # wrist is the origin
    xy = f[:HAND_LEN].reshape(21, 3)[:, :2]
    assert np.isclose(np.max(np.linalg.norm(xy, axis=1)), 1.0, atol=1e-5)


def test_hand_order_does_not_matter():
    a, b = random_hand(), random_hand()
    b[:, 0] += 0.3                                         # b is clearly to the right of a
    assert np.allclose(build_features([a, b]), build_features([b, a]))


def test_position_and_size_do_not_matter():
    a, b = random_hand(), random_hand()
    b[:, 0] += 0.3
    base = build_features([a, b])
    shifted = build_features([a + np.array([0.1, -0.05, 0], np.float32), b + np.array([0.1, -0.05, 0], np.float32)])
    assert np.allclose(base, shifted, atol=1e-4)
    scaled = build_features([a * 0.7, b * 0.7])
    assert np.allclose(base, scaled, atol=1e-4)


def test_mirror_twice_is_identity():
    h = random_hand()
    assert np.allclose(mirror_hands(mirror_hands([h]))[0], h, atol=1e-6)


@pytest.mark.parametrize("language", LANGUAGES.values(), ids=LANGUAGES)
def test_chart_cells_cover_all_letters(language):
    rects = [chart_cell(c, 582, 357, language.chart_box) for c in LETTERS]
    assert all(r is not None for r in rects)
    assert chart_cell("1", 582, 357, language.chart_box) is None


# ---------------------------------------------------------------- matcher
def synthetic_templates(n_letters=8, per_letter=30, noise=0.03):
    protos = [build_features([random_hand(), random_hand()]) for _ in range(n_letters)]
    X, y = [], []
    for i, p in enumerate(protos):
        for _ in range(per_letter):
            X.append(p + RNG.normal(0, noise, p.shape).astype(np.float32))
            y.append(LETTERS[i])
    return protos, np.stack(X), y


def test_matcher_recognises_noisy_prototypes_and_rejects_far_input():
    protos, X, y = synthetic_templates()
    m = TemplateMatcher(reject_distance=2.0)
    m.add(X, y, [SRC_EXTERNAL] * len(y))
    hits = 0
    for i, p in enumerate(protos):
        pred = m.predict(p + RNG.normal(0, 0.03, p.shape).astype(np.float32))
        hits += pred.label == LETTERS[i]
        assert abs(sum(pc for _, pc in pred.top3)) <= 1.0 + 1e-6
    assert hits == len(protos)
    far = m.predict(RNG.normal(0, 3.0, FEATURE_LEN).astype(np.float32))
    assert far.label is None                                # too far from everything


def test_matcher_prefers_user_templates_when_tied():
    p = build_features([random_hand(), random_hand()])
    m = TemplateMatcher(user_weight=0.5)
    m.add(np.stack([p, p]), ["A", "B"], [SRC_EXTERNAL, SRC_USER])
    query = p + 0.1                                         # not identical, so distances are above zero
    assert m.predict(query).label == "B"
    m.configure(user_weight=1.0)                            # equal weight: the first template wins the tie
    assert m.predict(query).label == "A"


def test_matcher_without_templates_is_safe():
    m = TemplateMatcher()
    assert not m.available
    assert m.predict(np.zeros(FEATURE_LEN, np.float32)).label is None


def test_templates_roundtrip(tmp_path):
    _, X, y = synthetic_templates(3, 5)
    path = tmp_path / "t.npz"
    save_templates(path, X, y, [SRC_USER] * len(y), ["s1"] * len(y))
    X2, y2, src2, sess2 = load_templates(path)
    assert X2.shape == X.shape and list(y2) == y and set(src2) == {SRC_USER} and set(sess2) == {"s1"}


def test_raw_points_roundtrip_and_rebuild_the_features(tmp_path):
    two, one = [random_hand(), random_hand()], [random_hand()]
    path = tmp_path / "raw.npz"
    # The stored features are deliberately stale: the raw points must win.
    save_templates(path, np.zeros((2, 10), np.float32), ["A", "C"], [SRC_USER] * 2, raw=[(two, 1.5), (one, 1.5)])
    X, y, _, _ = load_templates(path)
    assert np.allclose(X[0], build_features(two, 1.5)) and np.allclose(X[1], build_features(one, 1.5))
    raw = load_raw(path)
    assert [len(hands) for hands, _ in raw] == [2, 1]
    assert np.allclose(raw[0][0][1], two[1]) and raw[0][1] == pytest.approx(1.5)


def test_old_feature_only_samples_can_be_mixed_with_raw_ones(tmp_path):
    hands = [random_hand(), random_hand()]
    old = RNG.normal(size=FEATURE_LEN).astype(np.float32)
    path = tmp_path / "mixed.npz"
    save_templates(path, np.stack([old, np.zeros(FEATURE_LEN, np.float32)]), ["A", "B"], [SRC_USER] * 2,
                   raw=[None, (hands, 1.0)])
    X, _, _, _ = load_templates(path)
    assert np.allclose(X[0], old) and np.allclose(X[1], build_features(hands))
    assert load_raw(path)[0] is None


def test_wrong_feature_length_gives_clear_error(tmp_path):
    path = tmp_path / "bad.npz"
    save_templates(path, np.zeros((2, 10), np.float32), ["A", "B"], [0, 0])
    with pytest.raises(ValueError, match="expected 132"):
        TemplateMatcher.from_files([path])


# ------------------------------------------------------- smoothing / hold logic
def pred(label, conf=0.95):
    return Prediction(label, conf if label else 0.0)


def test_smoother_majority_vote():
    s = Smoother(5)
    out = [s.update(pred("A")) for _ in range(3)]
    assert out[-1][0] == "A"
    s.update(pred("B"))
    assert s.update(pred(None))[0] == "A"                   # A still holds 3 of 5
    s.update(pred(None))
    assert s.update(pred(None))[0] is None                  # no majority any more


def run_stream(hold, frames, dt=0.05, start=0.0):
    """Feed (label, conf, hands) frames at fixed time steps. Returns accepted events."""
    events, t = [], start
    for label, conf, hands in frames:
        ev = hold.update(label, conf, t, hands)
        if ev:
            events.append((round(t, 2), ev.kind, ev.letter))
        t += dt
    return events


def test_letter_added_after_hold_time():
    hold = HoldToAdd(hold_time=1.0, threshold=0.8)
    events = run_stream(hold, [("A", 0.95, True)] * 30)     # 1.5 s
    assert [(k, l) for _, k, l in events] == [("letter", "A")]
    assert events[0][0] >= 1.0


def test_same_letter_not_added_twice_without_a_break():
    hold = HoldToAdd(hold_time=0.5)
    events = run_stream(hold, [("A", 0.95, True)] * 80)     # 4 s of the same sign
    assert len(events) == 1


def test_same_letter_added_again_after_release():
    hold = HoldToAdd(hold_time=0.5, release_time=0.6)
    frames = [("L", 0.95, True)] * 15 + [(None, 0.0, False)] * 20 + [("L", 0.95, True)] * 15
    events = run_stream(hold, frames)
    assert [l for _, _, l in events] == ["L", "L"]


def test_different_stable_letter_unblocks():
    hold = HoldToAdd(hold_time=0.5)
    frames = [("A", 0.95, True)] * 15 + [("B", 0.95, True)] * 15 + [("A", 0.95, True)] * 15
    events = run_stream(hold, frames)
    assert [l for _, _, l in events] == ["A", "B", "A"]


def test_idle_low_confidence_and_no_hands_add_nothing():
    hold = HoldToAdd(hold_time=0.5, threshold=0.8)
    frames = ([("idle", 0.99, True)] * 40 + [("A", 0.5, True)] * 40 + [(None, 0.0, False)] * 40)
    assert run_stream(hold, frames) == []


def test_interrupted_hold_restarts():
    hold = HoldToAdd(hold_time=1.0)
    frames = [("A", 0.95, True)] * 15 + [("B", 0.95, True)] * 10 + [("A", 0.95, True)] * 15
    assert run_stream(hold, frames) == []                   # nothing was held for a full second


def test_auto_space_once_per_absence_and_never_at_start():
    hold = HoldToAdd(hold_time=0.3, auto_space=True, auto_space_delay=1.0)
    assert run_stream(hold, [(None, 0.0, False)] * 60) == []          # nothing typed yet, so no space
    hold.reset()
    frames = [("A", 0.95, True)] * 10 + [(None, 0.0, False)] * 100    # 5 s absent
    events = run_stream(hold, frames)
    assert [k for _, k, _ in events] == ["letter", "space"]           # exactly one space
    hold.set_text_state("A ")
    assert run_stream(hold, [(None, 0.0, False)] * 100, start=20) == []


def test_practice_only_letter_ignores_other_letters():
    hold = HoldToAdd(hold_time=0.5, only_letter="C")
    assert run_stream(hold, [("D", 0.95, True)] * 40) == []
    hold.reset()
    assert [l for _, _, l in run_stream(hold, [("C", 0.95, True)] * 20)] == ["C"]


def test_practice_session_never_repeats_target_in_a_row():
    session = PracticeSession(["A", "B", "C"], random.Random(1))
    targets = [session.next_target() for _ in range(50)]
    assert all(a != b for a, b in zip(targets, targets[1:]))
    session.succeed(); session.succeed(); session.skip()
    assert (session.score, session.streak, session.best_streak) == (2, 0, 2)


def test_settings_load_clamp_and_ignore_bad_values(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"hold_time": 99, "threshold": "oops", "smoothing": 0, "mirror": False, "junk": 1}))
    s = Settings.load(path)
    assert s.hold_time == 2.5 and s.threshold == 0.80 and s.smoothing == 1 and s.mirror is False
    path.write_text(json.dumps({"appearance": "dark", "hold_time": "2"}))
    s2 = Settings.load(path)
    assert s2.appearance == "dark" and s2.hold_time == 1.0
    path.write_text(json.dumps({"appearance": "pink", "language": "klingon"}))
    assert Settings.load(path).appearance == "system" and Settings.load(path).language == "bsl"
    path.write_text("not json")
    assert Settings.load(path).hold_time == 1.0
    s.hold_time = 1.7
    s.save(path)
    assert Settings.load(path).hold_time == 1.7


# --------------------------------------------------- real imported data (optional)
needs_data = pytest.mark.skipif(not BSL.external_templates.exists(), reason="run import_dataset.py first")


@needs_data
def test_imported_templates_have_expected_shape_and_letters():
    X, y, src, _ = load_templates(BSL.external_templates)
    assert X.shape[1] == FEATURE_LEN and np.isfinite(X).all()
    letters = set(y.tolist())
    assert letters <= set(LETTERS)
    assert {"A", "B", "C", "W", "X"} <= letters             # C comes from the one-hand file
    assert not letters & {"H", "J", "Y"}                    # not in the dataset


@needs_data
def test_held_out_accuracy_on_imported_data():
    from evaluate import accuracy, make_matcher, split_indices
    X, y, _, _ = load_templates(BSL.external_templates)
    tr, te = split_indices(y, 0.2, seed=3)
    assert accuracy(make_matcher(X[tr], y[tr]), X[te], y[te]) > 0.95


# --------------------------------------------- calibration flow with a fake camera
class FakeCap:
    def isOpened(self):
        return True

    def set(self, *_):
        return True

    def read(self):
        return True, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        pass


class FakeTracker:
    def __init__(self, *a, **k):
        self.hands = [random_hand(), random_hand()]

    def process(self, frame):
        return self.hands, None

    def draw(self, frame, result):
        pass

    def close(self):
        pass


def test_calibration_flow_saves_samples_for_chosen_letters(tmp_path, monkeypatch):
    import cv2
    out = tmp_path / "templates_user.npz"
    keys = iter([32] + [255] * 40 + [32] + [255] * 40 + [ord("q")])
    monkeypatch.setitem(calibrate.LANGUAGES, "bsl", replace(BSL, user_templates=out))
    monkeypatch.setattr(calibrate, "COUNTDOWN_S", 0)
    monkeypatch.setattr(calibrate, "open_camera", lambda i: FakeCap())
    monkeypatch.setattr(calibrate, "HandTracker", FakeTracker)
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys, ord("q")))
    monkeypatch.setattr("sys.argv", ["calibrate.py", "--letters", "H", "J", "--samples", "6", "--interval", "0"])
    calibrate.main()
    X, y, src, sess = load_templates(out)
    assert X.shape == (12, FEATURE_LEN)
    assert sorted(set(y.tolist())) == ["H", "J"] and set(src) == {SRC_USER}
    assert list(y).count("H") == 6 and list(y).count("J") == 6
    raw = load_raw(out)
    assert all(sample is not None and len(sample[0]) == 2 for sample in raw)
    assert raw[0][1] == pytest.approx(640 / 480)


def test_storing_a_recording_replaces_only_that_letter(tmp_path):
    out = tmp_path / "templates_user.npz"
    save_templates(out, np.ones((2, FEATURE_LEN), np.float32), ["A", "B"], [SRC_USER] * 2, ["old"] * 2)
    sample = ([random_hand(), random_hand()], 1.5)
    assert store_recording(out, "B", [sample] * 3, "new") == {"A": 1, "B": 3}
    X, y, src, sessions = load_templates(out)
    assert np.allclose(X[0], 1.0) and np.allclose(X[1], build_features(*sample))      # A has no raw points, still kept
    assert list(y) == ["A", "B", "B", "B"] and list(sessions) == ["old"] + ["new"] * 3 and set(src) == {SRC_USER}
    assert store_recording(out, "B", [sample], "more", append=True) == {"A": 1, "B": 4}


def test_a_failed_save_keeps_the_old_recordings(tmp_path, monkeypatch):
    out = tmp_path / "templates_user.npz"
    sample = ([random_hand(), random_hand()], 1.5)
    store_recording(out, "A", [sample], "old")

    def broken(path, **arrays):
        Path(path).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", broken)
    with pytest.raises(OSError):
        store_recording(out, "B", [sample], "new")
    assert list(load_templates(out)[1]) == ["A"]


# ------------------------------------------------------------------- recorder
def test_recorder_counts_down_then_collects_only_frames_with_the_right_hands():
    r = Recorder("H", 2, samples=3, interval=0.1, countdown=1.0)
    two, one = [random_hand(), random_hand()], [random_hand()]
    assert r.update(two, 1.5, 10.0) == "countdown" and r.seconds_left == 1
    assert r.update(two, 1.5, 10.9) == "countdown" and r.samples == []
    assert r.update(one, 1.5, 11.0) == "recording" and r.samples == []      # one hand is not enough for H
    r.update(two, 1.5, 11.1)
    r.update(two, 1.5, 11.15)                                                # too soon after the last one
    assert len(r.samples) == 1 and r.progress == pytest.approx(1 / 3)
    r.update(two, 1.5, 11.3)
    assert r.update(two, 1.5, 11.5) == "done"
    assert len(r.samples) == 3 and r.samples[0][1] == 1.5


def test_recorder_gives_up_without_usable_frames_and_c_needs_one_hand():
    r = Recorder("C", 1, samples=2, interval=0.0, countdown=0.0, timeout=5.0)
    r.update([random_hand()], 1.0, 0.0)
    assert len(r.samples) == 1
    assert r.update([random_hand(), random_hand()], 1.0, 4.0) == "recording" and len(r.samples) == 1
    assert r.update([], 1.0, 5.1) == "failed"


# ------------------------------------------------------------------ languages
def test_languages_never_share_files():
    paths = [p for lang in LANGUAGES.values() for p in (lang.external_templates, lang.user_templates, lang.chart_path)]
    assert len(set(paths)) == len(paths)
    assert [BSL.hands_for(c) for c in "ACH"] == [2, 1, 2] and {ASL.hands_for(c) for c in LETTERS} == {1}
    assert BSL.letters == LETTERS and len(ASL.letters) == 24 and not {"J", "Z"} & set(ASL.letters)


def single_hand_matcher():
    signs = {c: random_hand() for c in "ABC"}
    m = TemplateMatcher(single_hand=True)
    m.add(np.stack([build_features([h], 1.5) for h in signs.values()]), list(signs), [SRC_EXTERNAL] * 3)
    return m, signs


def test_single_hand_matcher_accepts_either_hand():
    m, signs = single_hand_matcher()
    for letter, h in signs.items():
        assert m.predict_hands([h], 1.5).label == letter
        flipped = m.predict_hands(mirror_hands([h]), 1.5)
        assert flipped.label == letter and flipped.distance == pytest.approx(0.0, abs=1e-2)
    assert m.counts()["A"] == (1, 0)                        # mirroring must not change the number of examples


def test_single_hand_matcher_ignores_the_other_hand():
    m, signs = single_hand_matcher()
    resting = random_hand() * 3.0
    for hands in ([signs["B"], resting], [resting, signs["B"]]):
        assert m.predict_hands(hands, 1.5).label == "B"


def test_two_hand_matching_is_not_mirrored():
    m = TemplateMatcher()
    hands = [random_hand(), random_hand() + np.array([0.3, 0, 0], np.float32)]
    m.add(build_features(hands, 1.5)[None], ["A"], [SRC_EXTERNAL])
    assert m.predict_hands(hands, 1.5).distance == pytest.approx(0.0, abs=1e-2)
    assert m.predict_hands(mirror_hands(hands), 1.5).distance > 0.5


def test_asl_importer_reads_samples_and_skips_bad_files(tmp_path, monkeypatch):
    good = [{"x": 0.5 + i / 100, "y": 0.5 - i / 90, "z": i / 1000} for i in range(21)]
    for letter in "ABJ":
        (tmp_path / letter).mkdir()
        (tmp_path / letter / "1.json").write_text(json.dumps(good))
    for i, bad in enumerate(["not json", "{}", json.dumps(good[:5]), json.dumps([{"x": 1}] * 21), "5"]):
        (tmp_path / "A" / f"bad{i}.json").write_text(bad)
    out = tmp_path / "asl.npz"
    monkeypatch.setattr(import_asl, "ASL", replace(ASL, external_templates=out))
    monkeypatch.setattr("sys.argv", ["import_asl.py", "--source", str(tmp_path),
                                     "--photos", str(tmp_path / "none.zip")])
    import_asl.main()
    X, y, src, _ = load_templates(out)
    assert y.tolist() == ["A", "B"] and set(src) == {SRC_EXTERNAL}      # J is a moving sign
    assert np.allclose(X[0, FLAGS_START:], [1, 0])


@pytest.mark.skipif(not ASL.external_templates.exists(), reason="run import_asl.py first")
def test_asl_templates_have_every_still_letter_and_recognise_held_out_samples():
    from evaluate import accuracy, make_matcher, split_indices
    X, y, _, _ = load_templates(ASL.external_templates)
    assert sorted(set(y.tolist())) == ASL.letters
    tr, te = split_indices(y, 0.2, seed=3)
    m = make_matcher(X[tr], y[tr], single_hand=True)
    flip = np.ones(FEATURE_LEN, np.float32)
    flip[:HAND_LEN:3] = -1
    assert accuracy(m, X[te], y[te]) > 0.9
    assert accuracy(m, X[te] * flip, y[te]) > 0.9


def test_calibrate_asl_keeps_only_one_hand_frames(tmp_path, monkeypatch):
    import cv2
    out = tmp_path / "asl_user.npz"
    monkeypatch.setitem(calibrate.LANGUAGES, "asl", replace(ASL, user_templates=out))
    monkeypatch.setattr(calibrate, "COUNTDOWN_S", 0)
    monkeypatch.setattr(calibrate, "open_camera", lambda i: FakeCap())

    class Changing(FakeTracker):
        n = 0

        def process(self, frame):
            Changing.n += 1
            return self.hands[:1 + Changing.n % 2], None

    monkeypatch.setattr(calibrate, "HandTracker", Changing)
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    keys = iter([32] + [255] * 30)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys, ord("q")))
    monkeypatch.setattr("sys.argv", ["calibrate.py", "--language", "asl", "--letters", "A", "J", "--samples", "5",
                                     "--interval", "0"])
    calibrate.main()
    assert load_templates(out)[1].tolist() == ["A"] * 5 and {len(hands) for hands, _ in load_raw(out)} == {1}


def test_palm_view_ignores_mirroring_and_mostly_ignores_turning():
    hand = random_hand()
    view = palm_view(build_features([hand], 1.0)[None]).reshape(21, 4)
    mirrored = palm_view(build_features(mirror_hands([hand]), 1.0)[None]).reshape(21, 4)
    assert np.allclose(view[:, :2], mirrored[:, :2], atol=1e-3)
    turned = hand.copy()                                    # a quarter turn in the image
    turned[:, 0], turned[:, 1] = -hand[:, 1], hand[:, 0]
    turned = palm_view(build_features([turned], 1.0)[None]).reshape(21, 4)
    assert np.allclose(view[:, :2], turned[:, :2], atol=1e-3)
    assert not np.allclose(view[:, 2:], turned[:, 2:], atol=1e-1)


def test_palm_view_survives_a_collapsed_hand():
    assert np.isfinite(palm_view(np.zeros((2, FEATURE_LEN), np.float32))).all()


def test_choose_photos_spreads_over_each_person():
    names = [f"asl_dataset/A/P{p}_A_{i}.jpg" for p in (1, 10) for i in range(100, 0, -1)]
    names += ["asl_dataset/J/P1_J_1.jpg", "asl_dataset/3/P1_3_1.jpg", "asl_dataset/A/P1_B_1.jpg", "readme.txt"]
    chosen = import_asl.choose_photos(names, 5)
    assert set(chosen) == {("A", 1), ("A", 10)}
    numbers = [int(n.split("_")[-1][:-4]) for n in chosen["A", 10]]
    assert numbers[0] == 1 and numbers[-1] == 100 and len(set(numbers)) == 5 and numbers == sorted(numbers)
    assert len(import_asl.choose_photos(names, 500)["A", 1]) == 100


@pytest.mark.skipif(not ASL.external_templates.exists(), reason="run import_asl.py first")
def test_asl_recognises_a_person_it_has_never_seen():
    from evaluate import accuracy, make_matcher
    X, y, _, session = load_templates(ASL.external_templates)
    person = session == "asl-hg-P9"
    if not person.any():
        pytest.skip("imported without ASL-HG")
    assert accuracy(make_matcher(X[~person], y[~person], single_hand=True), X[person], y[person]) > 0.8
