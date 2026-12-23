"""GUI tests. They need a display (on a server use: xvfb-run -a python -m pytest tests -q).

The window is built for real. The camera and hand tracker are replaced by fakes,
so no webcam is needed.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")
pytest.importorskip("customtkinter")

import app as appmod
from languages import ASL, BSL
from logic import Recorder, Settings
from matcher import SRC_EXTERNAL, Prediction, TemplateMatcher, load_templates
from utils import LETTERS, build_features

RNG = np.random.default_rng(1)
ASPECT = 640 / 480


def hand() -> np.ndarray:
    h = RNG.uniform(-0.1, 0.1, size=(21, 3)).astype(np.float32)
    h[0] = 0
    return h + np.array([0.5, 0.5, 0.0], dtype=np.float32)


PROTOS = {c: [hand(), hand()] for c in "ABCDE"}


def make_matcher() -> TemplateMatcher:
    m = TemplateMatcher(reject_distance=2.0)
    X, y = [], []
    for c, hands in PROTOS.items():
        for _ in range(10):
            X.append(build_features(hands, ASPECT) + RNG.normal(0, 0.01, 132).astype(np.float32))
            y.append(c)
    m.add(np.stack(X), y, [SRC_EXTERNAL] * len(y))
    return m


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    created = []

    def factory(with_templates=True):
        monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "settings.json")
        for language in (BSL, ASL):                         # never the real recordings
            monkeypatch.setitem(appmod.LANGUAGES, language.code,
                                replace(language, user_templates=tmp_path / f"user_{language.code}.npz"))
        if with_templates:
            monkeypatch.setattr(appmod.TemplateMatcher, "from_files", classmethod(lambda cls, *a, **k: make_matcher()))
        else:
            monkeypatch.setattr(appmod.TemplateMatcher, "from_files", classmethod(lambda cls, *a, **k: TemplateMatcher()))
        try:
            a = appmod.App(autostart=False, scan_cameras=False)
        except tk.TclError as exc:
            pytest.skip(f"no display available: {exc}")
        a.settings.hold_time = 0.3
        a.apply_settings()
        created.append(a)
        return a

    yield factory
    for a in created:
        try:
            a.stop_camera()
            a.destroy()
        except tk.TclError:
            pass


def pump(a, seconds):
    """Run the real event loop for a while.

    Not a.update(): with a fast camera there is always another frame to draw, so update() may never return.
    """
    a.after(int(seconds * 1000), a.quit)
    a.mainloop()


FRAME = np.full((360, 640, 3), 120, np.uint8)


def feed(a, label, seconds, hands=2, conf=0.95):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pred = Prediction(label, conf, [(label, conf)]) if label else None
        a.queue.put({"type": "frame", "image": FRAME, "hands": hands if label else 0, "pred": pred, "fps": 30.0})
        a._drain()
        a.update()
        time.sleep(0.02)


def test_round_corners_blend_into_the_background():
    picture = np.full((60, 100, 3), 200, np.uint8)
    appmod.round_corners(picture, 12, (10, 20, 30))
    for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert picture[y, x].tolist() == [10, 20, 30]
    assert (picture[12:-12] == 200).all() and (picture[:, 12:-12] == 200).all()
    assert (picture == picture[::-1, ::-1])[..., 0].all()               # the same on every side


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_no_panel_shows_behind_the_video(make_app, mode):
    a = make_app()
    a.settings.appearance = mode
    a.apply_settings()
    for page, view in (("Detect", a.camera), ("Settings", a.settings_page.camera)):
        a.show_page(page)
        a.update()
        feed(a, "A", 0.2)
        page_color = a.winfo_rgb(view._apply_appearance_mode(view._bg_color))
        assert view.cget("fg_color") == "transparent"
        assert a.winfo_rgb(view.message._label.cget("bg")) == page_color
        corner = view._image.cget("light_image").getpixel((0, 0))
        assert corner == tuple(c // 257 for c in page_color)
        view.show_message("Camera stopped")
        assert view.cget("fg_color") == appmod.VIDEO_BG


def test_letters_are_added_erased_and_reset(make_app, monkeypatch):
    a = make_app()
    feed(a, "A", 0.6)
    feed(a, None, 0.8)
    feed(a, "B", 0.6)
    assert a.text == "AB"
    assert a.text_strip.box.get("1.0", "end").strip() == "AB"
    a.erase()
    assert a.text == "A"
    a.add_space()
    assert a.text == "A "
    a.reset_text()
    assert a.text == ""


def test_reset_asks_before_clearing_long_text(make_app, monkeypatch):
    a = make_app()
    a.text = "X" * 20
    monkeypatch.setattr(appmod.messagebox, "askyesno", lambda *args, **kw: False)
    a.reset_text()
    assert a.text == "X" * 20
    monkeypatch.setattr(appmod.messagebox, "askyesno", lambda *args, **kw: True)
    a.reset_text()
    assert a.text == ""


def test_keyboard_shortcuts(make_app):
    a = make_app()
    a.text = "AB"
    a.focus_force()
    a.update()
    a.event_generate("<BackSpace>")
    a.update()
    assert a.text == "A"
    a.event_generate("<space>")
    a.update()
    assert a.text == "A "
    a.event_generate("<Escape>")
    a.update()
    assert a.text == ""


def test_copy_puts_text_on_the_clipboard(make_app):
    a = make_app()
    a.text = "HELLO"
    a.copy_text()
    a.update()
    assert a.clipboard_get() == "HELLO"
    assert "Copied" in a.text_strip.note.cget("text")


def test_idle_and_one_second_flicker_add_nothing(make_app):
    a = make_app()
    a.settings.hold_time = 1.0
    a.apply_settings()
    a.hold.hold_time = 1.0
    feed(a, "A", 0.4)
    feed(a, "B", 0.4)
    feed(a, None, 0.3)
    assert a.text == ""


def test_status_messages(make_app):
    a = make_app()
    feed(a, None, 0.1)
    assert a.status_label.cget("text") == "No hands detected"
    feed(a, "A", 0.1, hands=1, conf=0.3)
    assert "1 hand detected" in a.status_label.cget("text")
    assert "both hands" in a.status_label.cget("text")
    feed(a, "A", 0.1, hands=2)
    assert a.status_label.cget("text") == "2 hands detected"


def test_practice_mode_scores_and_does_not_touch_text(make_app):
    a = make_app()
    a.show_page("Practise")
    a.toggle_practice()
    assert a.practice is not None and a.practice_panel.target.cget("text") in PROTOS
    target = a.practice_panel.target.cget("text")
    feed(a, target, 0.7)
    assert a.practice.score == 1 and a.practice.streak == 1
    assert a.text == ""                                    # letters are not added to the text in practice
    assert "Correct" in a.practice_strip.message.cget("text")
    pump(a, 1.4)                                           # next target appears after a short pause
    assert a.practice.target is not None
    a.skip_practice()
    assert a.practice.streak == 0
    a.toggle_practice()
    assert a.practice is None


def test_wrong_letter_in_practice_does_not_score(make_app):
    a = make_app()
    a.show_page("Practise")
    a.toggle_practice()
    target = a.practice_panel.target.cget("text")
    wrong = next(c for c in PROTOS if c != target)
    feed(a, wrong, 0.8)
    assert a.practice.score == 0


def test_app_opens_without_templates_and_explains(make_app):
    a = make_app(with_templates=False)
    assert "No templates found" in a.banner.cget("text")
    feed(a, None, 0.1)
    a.queue.put({"type": "frame", "image": FRAME, "hands": 2, "pred": None, "fps": 20.0})
    pump(a, 0.1)                                           # frames still display, nothing crashes
    a.show_page("Practise")
    a.toggle_practice()
    assert a.practice is None
    assert "No letters to practise" in a.practice_strip.message.cget("text")


def test_error_message_is_shown_in_the_banner(make_app):
    a = make_app()
    a.queue.put({"type": "error", "message": "Cannot open camera 3."})
    pump(a, 0.1)
    assert a.banner.cget("text") == "Cannot open camera 3."


def test_settings_page_changes_apply_and_save(make_app, tmp_path):
    a = make_app()
    a.show_page("Settings")
    a.update()
    win = a.settings_page
    slider, label, fmt = win._sliders["hold_time"]
    slider.set(2.0)
    win._on_slider("hold_time", 2.0)
    assert a.settings.hold_time == 2.0 and a.hold.hold_time == 2.0 and "2.0" in label.cget("text")
    win._on_slider("smoothing", 11.4)
    assert a.settings.smoothing == 11
    win._switches["auto_space"].select()
    win._on_switch("auto_space")
    assert a.settings.auto_space is True and a.hold.auto_space is True
    assert Settings.load(tmp_path / "settings.json").hold_time == 2.0
    win._reset()
    assert a.settings.hold_time == 1.0 and a.settings.auto_space is False
    win._on_appearance("Dark")
    assert appmod.ctk.get_appearance_mode() == "Dark"
    assert Settings.load(tmp_path / "settings.json").appearance == "dark"
    win._on_appearance("Light")
    assert appmod.ctk.get_appearance_mode() == "Light"


def test_each_page_shows_only_its_own_parts(make_app):
    a = make_app()
    parts = {"Detect": [a.live, a.detect_panel, a.text_strip], "Practise": [a.live, a.practice_panel, a.practice_strip],
             "Alphabet": [a.alphabet_page], "Settings": [a.settings_page]}
    everything = {w for widgets in parts.values() for w in widgets}
    for page, widgets in parts.items():
        a.nav[page].invoke()
        a.update()
        assert a.page == page
        assert {w for w in everything if w.winfo_ismapped()} == set(widgets)


def test_letters_are_only_added_on_the_detect_page(make_app):
    a = make_app()
    for page in ("Practise", "Alphabet", "Settings"):
        a.show_page(page)
        feed(a, "A", 0.6)
        a.event_generate("<space>")
        a.update()
    assert a.text == ""
    assert "Letter: A" in a.settings_page.preview.cget("text")       # the preview shows it instead
    a.show_page("Detect")
    feed(a, "A", 0.6)
    assert a.text == "A"


def test_practice_score_survives_leaving_the_page(make_app):
    a = make_app()
    a.show_page("Practise")
    a.toggle_practice()
    feed(a, a.practice_panel.target.cget("text"), 0.7)
    a.show_page("Detect")
    pump(a, 1.4)
    target = a.practice_panel.target.cget("text")
    feed(a, target, 0.6)
    assert a.practice.score == 1 and a.text == target
    a.show_page("Practise")
    feed(a, target, 0.7)
    assert a.practice.score == 2


def test_stopping_during_the_correct_pause_does_not_change_the_next_session(make_app):
    a = make_app()
    a.show_page("Practise")
    a.toggle_practice()
    feed(a, a.practice_panel.target.cget("text"), 0.7)
    a.toggle_practice()
    a.toggle_practice()
    target = a.practice.target
    pump(a, 1.4)                                           # the old "next letter" timer must be gone
    assert a.practice.target == target and a.practice.score == 0


@pytest.mark.skipif(not BSL.chart_path.exists(), reason="the BSL chart is not in the repository")
def test_alphabet_page_shows_pictures_and_missing_letters(make_app):
    a = make_app()
    a.show_page("Alphabet")
    a.update()
    page = a.alphabet_page
    page.fit_pictures()
    assert a.chart is not None and all(parts["image"] is not None for parts in page.tiles.values())
    assert page.tiles["A"]["state"].cget("text") == "" and page.tiles["H"]["state"].cget("text") == "No examples"
    page.select("H")
    assert "can't be detected" in page.counts.cget("text") and "moves" in page.advice.cget("text")
    assert page.record_button.cget("text") == "Record"
    page.select("B")
    assert "10 dataset examples" in page.counts.cget("text")


@pytest.mark.skipif(not ASL.chart_path.exists(), reason="the ASL chart is not in the repository")
def test_switching_language_changes_examples_chart_and_rules(make_app, tmp_path, monkeypatch):
    a = make_app()
    loaded = []
    monkeypatch.setattr(appmod.TemplateMatcher, "from_files",
                        classmethod(lambda cls, paths, **kw: (loaded.append((paths, kw)), make_matcher())[1]))
    a.text = "HI"
    a.show_page("Practise")
    a.toggle_practice()
    a.show_page("Alphabet")
    a.update()
    page = a.alphabet_page
    page.fit_pictures()
    before = page.tiles["B"]["image"]
    a.set_language("asl")
    a.update()
    paths, options = loaded[-1]
    assert [p.name for p in paths] == ["templates_external_asl.npz", "user_asl.npz"]
    assert options["single_hand"] and options["temperature"] == ASL.temperature
    assert a.language.code == "asl" and a.practice is None and a.text == "HI"
    assert a.chart.size == (3192, 1904) and page.tiles["B"]["image"] is not before
    assert Settings.load(tmp_path / "settings.json").language == "asl"
    assert page.tiles["J"]["state"].cget("text") == "Not yet"
    page.select("J")
    assert not page.record_button.winfo_manager() and "Not supported" in page.counts.cget("text")
    page.select("H")                                        # moves in BSL, but not in ASL
    assert page.record_button.winfo_manager() and "moves" not in page.advice.cget("text")
    a.settings_page._reset()
    assert a.settings.language == "asl"                     # resetting the sliders keeps the language
    a.set_language("bsl")
    assert loaded[-1][0][0].name == "templates_external.npz" and not loaded[-1][1]["single_hand"]


def test_the_app_starts_in_the_saved_language(make_app, tmp_path):
    Settings(language="asl").save(tmp_path / "settings.json")
    a = make_app()
    assert a.language.code == "asl" and a.language_choice.get() == "ASL"


def test_one_hand_is_fine_in_asl(make_app):
    a = make_app()
    a.set_language("asl")
    feed(a, "A", 0.1, hands=1, conf=0.3)
    assert a.status_label.cget("text") == "1 hand detected"


def test_app_works_without_the_chart_image(make_app, monkeypatch, tmp_path):
    monkeypatch.setattr(appmod.App, "_load_chart", lambda self: None)
    a = make_app()
    a.show_page("Practise")
    a.toggle_practice()
    a.show_page("Alphabet")
    a.update()
    a.alphabet_page.select("C")
    assert a.chart is None and "Chart not found" in a.alphabet_page.picture.cget("text")


# ------------------------------------------- the real worker thread with a fake camera
class FakeCap:
    def __init__(self, opened=True):
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, *_):
        return True

    def read(self):
        time.sleep(0.01)
        return True, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


class FakeTracker:
    letter = "A"

    def __init__(self, *a, **k):
        pass

    def process(self, frame):
        return PROTOS[FakeTracker.letter], None

    def draw(self, frame, result):
        pass

    def close(self):
        pass


def test_worker_reports_a_camera_that_cannot_be_opened(make_app, monkeypatch):
    a = make_app()
    monkeypatch.setattr(appmod, "open_camera", lambda i: FakeCap(opened=False))
    a.start_camera()
    pump(a, 0.6)
    assert "Cannot open camera" in a.banner.cget("text")
    assert a.start_button.cget("text") == "Start" and a.worker is None


def test_worker_pipeline_adds_a_letter_and_supports_pause_and_stop(make_app, monkeypatch):
    a = make_app()
    cap = FakeCap()
    FakeTracker.letter = "C"
    monkeypatch.setattr(appmod, "open_camera", lambda i: cap)
    monkeypatch.setattr(appmod, "HandTracker", FakeTracker)
    a.start_camera()
    pump(a, 1.6)
    assert a.text == "C"
    assert a.status_label.cget("text") == "2 hands detected"
    assert a.fps_label.cget("text").startswith("FPS: ") and a.fps_label.cget("text") != "FPS: -"
    a.toggle_pause()
    assert a.worker.paused.is_set() and a.pause_button.cget("text") == "Resume"
    pump(a, 0.4)
    assert a.status_label.cget("text") == "Paused"
    a.toggle_pause()
    assert a.pause_button.cget("text") == "Pause"
    t0 = time.monotonic()
    a.stop_camera()
    assert time.monotonic() - t0 < 2.5 and cap.released and a.worker is None
    assert a.start_button.cget("text") == "Start"


@pytest.fixture
def recording_app(make_app, monkeypatch):
    """An app with a fake camera, quick recordings, and real loading of recorded templates."""
    a = make_app()

    def from_files(cls, *args, **kw):
        m = make_matcher()
        if a.language.user_templates.exists():
            m.add(*load_templates(a.language.user_templates)[:3])
        return m

    monkeypatch.setattr(appmod.TemplateMatcher, "from_files", classmethod(from_files))
    monkeypatch.setattr(appmod, "Recorder", lambda c, hands: Recorder(c, hands, samples=5, interval=0.0, countdown=0.3, timeout=0.5))
    monkeypatch.setattr(appmod, "open_camera", lambda i: FakeCap())
    monkeypatch.setattr(appmod, "HandTracker", FakeTracker)
    monkeypatch.setitem(PROTOS, "H", [hand(), hand()])
    monkeypatch.setattr(FakeTracker, "letter", "H")
    a.show_page("Alphabet")
    a.alphabet_page.select("H")
    return a


def test_recording_a_missing_letter_makes_it_work_at_once(recording_app):
    a, page = recording_app, recording_app.alphabet_page
    page.record_button.invoke()                             # also starts the camera
    a.update_idletasks()
    assert page.recorder is not None and page.record_button.cget("text") == "Cancel"
    assert page.recording.winfo_manager() and not page.grid_box.winfo_manager()
    pump(a, 1.5)
    assert page.recorder is None and page.grid_box.winfo_manager() and not page.recording.winfo_manager()
    assert "Saved 5 examples of H" in page.advice.cget("text")
    assert "5 of your own" in page.counts.cget("text") and page.tiles["H"]["state"].cget("text") == ""
    assert a.worker.matcher is a.matcher
    a.show_page("Detect")
    pump(a, 1.0)
    assert a.text == "H"


def test_asl_recordings_use_one_hand_and_their_own_file(recording_app, monkeypatch):
    a = recording_app
    monkeypatch.setitem(PROTOS, "H", [hand()])
    a.set_language("asl")
    a.alphabet_page.select("H")
    a.alphabet_page.toggle_recording()
    pump(a, 1.5)
    assert load_templates(appmod.LANGUAGES["asl"].user_templates)[1].tolist() == ["H"] * 5
    assert not appmod.LANGUAGES["bsl"].user_templates.exists()


def test_switching_language_while_recording_saves_nothing(recording_app):
    a = recording_app
    a.alphabet_page.toggle_recording()
    pump(a, 0.2)
    a.set_language("asl")
    pump(a, 0.8)
    assert a.alphabet_page.recorder is None
    assert not any(language.user_templates.exists() for language in appmod.LANGUAGES.values())


def test_recording_again_asks_first_and_replaces(recording_app, monkeypatch):
    a, page = recording_app, recording_app.alphabet_page
    page.toggle_recording()
    pump(a, 1.5)
    assert page.record_button.cget("text") == "Record again"
    monkeypatch.setattr(appmod.messagebox, "askyesno", lambda *args, **kw: False)
    page.toggle_recording()
    assert page.recorder is None
    monkeypatch.setattr(appmod.messagebox, "askyesno", lambda *args, **kw: True)
    page.toggle_recording()
    pump(a, 1.5)
    assert load_templates(a.language.user_templates)[1].tolist() == ["H"] * 5


@pytest.mark.parametrize("leave", [
    lambda a: a.alphabet_page.record_button.invoke(), lambda a: a._on_escape(), lambda a: a.show_page("Detect"),
    lambda a: a.stop_camera(), lambda a: a.toggle_pause()], ids=["cancel", "escape", "page", "stop", "pause"])
def test_leaving_a_recording_saves_nothing(recording_app, leave):
    a = recording_app
    a.alphabet_page.toggle_recording()
    pump(a, 0.2)
    assert a.alphabet_page.recorder.state == "countdown"
    leave(a)
    pump(a, 0.6)
    assert a.alphabet_page.recorder is None and not a.language.user_templates.exists()


def test_recording_without_both_hands_explains_and_saves_nothing(recording_app, monkeypatch):
    a = recording_app
    monkeypatch.setitem(PROTOS, "H", [hand()])
    a.alphabet_page.toggle_recording()
    pump(a, 1.6)
    assert a.alphabet_page.recorder is None and not a.language.user_templates.exists()
    assert "could not see both hands" in a.alphabet_page.advice.cget("text")


def test_a_recording_that_cannot_be_saved_is_reported(recording_app, monkeypatch):
    def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(appmod, "store_recording", broken)
    recording_app.alphabet_page.toggle_recording()
    pump(recording_app, 1.2)
    assert "disk full" in recording_app.alphabet_page.advice.cget("text")


def test_recording_with_a_paused_or_missing_camera(recording_app, monkeypatch):
    a = recording_app
    a.start_camera()
    a.toggle_pause()
    a.alphabet_page.toggle_recording()                      # resumes the camera
    assert not a.worker.paused.is_set() and a.alphabet_page.recorder is not None
    a.stop_camera()
    monkeypatch.setattr(appmod, "open_camera", lambda i: FakeCap(opened=False))
    a.alphabet_page.toggle_recording()
    pump(a, 0.6)
    assert a.alphabet_page.recorder is None and "Cannot open camera" in a.banner.cget("text")


def test_camera_that_disappears_stops_cleanly(make_app, monkeypatch):
    a = make_app()

    class DyingCap(FakeCap):
        def read(self):
            return False, None

    monkeypatch.setattr(appmod, "open_camera", lambda i: DyingCap())
    monkeypatch.setattr(appmod, "HandTracker", FakeTracker)
    a.start_camera()
    pump(a, 1.8)
    assert "stopped sending pictures" in a.banner.cget("text")
    assert a.start_button.cget("text") == "Start"


def test_letters_constant_is_complete():
    assert LETTERS[0] == "A" and LETTERS[-1] == "Z" and len(LETTERS) == 26
