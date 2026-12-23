"""Sign Language Detector: desktop app (CustomTkinter, light and dark).

Four pages, chosen in the sidebar: Detect, Practise, Alphabet and Settings.
Detection runs in a background thread; the window only draws results, so it
stays responsive.

Run:  python app.py
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import fields
from datetime import datetime
from tkinter import messagebox
from typing import Dict, List, Optional

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageChops

from languages import LANGUAGES
from logic import APPEARANCES, HoldToAdd, PracticeSession, Recorder, Settings, Smoother
from matcher import Prediction, TemplateMatcher, store_recording
from utils import CHART_COLS, LETTERS, SETTINGS_PATH, HandTracker, chart_picture_box, list_cameras, open_camera

# ------------------------------------------------------------------ style
# Every colour is a (light, dark) pair. Navy and tan come from the alphabet chart.
CANVAS = ("#F3F5F9", "#11161F")
SURFACE = ("#FFFFFF", "#1A212D")
LINE = ("#DCE1EA", "#2D3746")
HOVER = ("#E6EAF2", "#263041")
TEXT = ("#15233B", "#E9EDF5")
MUTED = ("#55627A", "#9DA9BD")
ACCENT = ("#1F3F73", "#9DBCF2")
ACCENT_HOVER = ("#17315B", "#B7CEF6")
ON_ACCENT = ("#FFFFFF", "#101A2C")
HOLD = ("#C4862B", "#DFB06C")
GREEN = ("#15803D", "#5CCB85")
AMBER = ("#A85A08", "#F0B255")
RED = ("#C02626", "#F58A8A")
GRAY = ("#8D98AB", "#77849A")
PAPER_DARK = (232, 228, 218)                # chart pictures are toned down in dark mode
PAPER = ("#FFFFFF", "#%02X%02X%02X" % PAPER_DARK)
ON_PAPER = "#1F3F73"
AMBER_ON_PAPER = "#8F4A05"
KNOB = ("#FFFFFF", "#F4F6FA")
VIDEO_BG = "#0D1118"
VIDEO_TEXT = "#B9C3D4"

SIDE_PANEL = 290                            # width of the panel beside the camera
STRIP_MIN = 190                             # height kept free below the camera
PAGES = ("Detect", "Practise", "Alphabet", "Settings")
SHORTCUT_NOTE = "Backspace erases, Space adds a space, Esc clears"
PRACTICE_HINT = "Hold the sign until the bar is full."


def font_family() -> Optional[str]:
    if sys.platform.startswith("win"):
        return "Segoe UI"
    if sys.platform == "darwin":
        return "Helvetica Neue"
    return None


def make_font(size: int, weight: str = "normal") -> ctk.CTkFont:
    return ctk.CTkFont(family=font_family(), size=size, weight=weight)


def letter_font(size: int) -> ctk.CTkFont:
    """Serif, so that a capital I cannot be mistaken for an L."""
    return ctk.CTkFont(family="Georgia", size=size, weight="bold")


def label(master, text="", size=13, color=TEXT, weight="normal", **kw) -> ctk.CTkLabel:
    kw.setdefault("pady", 2)                # otherwise macOS cuts off the bottom of g, p and y
    return ctk.CTkLabel(master, text=text, font=make_font(size, weight), text_color=color, **kw)


def primary_button(master, text, command, **kw):
    kw.setdefault("height", 36)
    return ctk.CTkButton(master, text=text, command=command, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                         text_color=ON_ACCENT, corner_radius=8, font=make_font(14, "bold"), **kw)


def secondary_button(master, text, command, **kw):
    kw.setdefault("height", 36)
    return ctk.CTkButton(master, text=text, command=command, fg_color="transparent", hover_color=HOVER,
                         text_color=TEXT, border_width=1, border_color=LINE, corner_radius=8,
                         font=make_font(14), **kw)


def switch(master, text, command, size=14) -> ctk.CTkSwitch:
    return ctk.CTkSwitch(master, text=text, command=command, fg_color=GRAY, progress_color=ACCENT,
                         button_color=KNOB, button_hover_color=KNOB, text_color=TEXT, font=make_font(size))


class Segments(ctk.CTkSegmentedButton):
    """A row of choices whose selected one has readable text, which CustomTkinter has no option for."""

    def __init__(self, master, values: List[str], command, **kw):
        super().__init__(master, values=values, command=lambda choice: (self._color(), command(choice)), height=34,
                         font=make_font(13), fg_color=LINE, unselected_color=LINE, unselected_hover_color=HOVER,
                         selected_color=ACCENT, selected_hover_color=ACCENT_HOVER, text_color=TEXT, **kw)

    def choose(self, value: str) -> None:
        """Select without calling the command."""
        self.set(value)
        self._color()

    def _color(self) -> None:
        for name, button in self._buttons_dict.items():
            button.configure(text_color=ON_ACCENT if name == self.get() else TEXT)


def card(master, **kw) -> ctk.CTkFrame:
    return ctk.CTkFrame(master, fg_color=SURFACE, corner_radius=12, **kw)


def bar(master, color, height=10) -> ctk.CTkProgressBar:
    b = ctk.CTkProgressBar(master, height=height, progress_color=color, fg_color=LINE)
    b.set(0)
    return b


def paper_image(picture: Image.Image, size) -> ctk.CTkImage:
    """A chart picture on white, with a softer version for dark mode."""
    toned = ImageChops.multiply(picture, Image.new("RGB", picture.size, PAPER_DARK))
    return ctk.CTkImage(light_image=picture, dark_image=toned, size=size)


def blank_image() -> ctk.CTkImage:
    """Shows nothing. Used instead of None, because Tk keeps a stale reference otherwise."""
    return ctk.CTkImage(light_image=Image.new("RGBA", (1, 1), (0, 0, 0, 0)), size=(1, 1))


def fit(size, box) -> tuple:
    scale = min(box[0] / size[0], box[1] / size[1])
    return max(1, int(size[0] * scale)), max(1, int(size[1] * scale))


# ------------------------------------------------------------ camera worker
class DetectorWorker(threading.Thread):
    """Reads the camera, tracks hands and matches templates in the background.

    Results go to a queue as dictionaries:
        {"type": "frame", "image": RGB array, "hands": int, "pred": Prediction or None, "fps": float,
         "points": list of (21, 3) arrays, "aspect": width / height}
        {"type": "status", "state": "starting" | "running" | "stopped"}
        {"type": "error", "message": str}
    """

    def __init__(self, camera_index: int, matcher: TemplateMatcher, settings: Settings, out: "queue.Queue"):
        super().__init__(daemon=True)
        self.camera_index = camera_index
        self.matcher = matcher
        self.settings = settings
        self.out = out
        self._stop_flag = threading.Event()
        self.paused = threading.Event()

    def stop(self) -> None:
        self._stop_flag.set()

    def _put(self, msg: dict) -> None:
        try:
            self.out.put_nowait(msg)
        except queue.Full:
            try:
                self.out.get_nowait()       # drop the oldest message
            except queue.Empty:
                pass
            try:
                self.out.put_nowait(msg)
            except queue.Full:
                pass

    def run(self) -> None:
        self._put({"type": "status", "state": "starting"})
        cap = open_camera(self.camera_index)
        if cap is None or not cap.isOpened():
            self._put({"type": "error", "message": f"Cannot open camera {self.camera_index}. Close other apps "
                       "that use the webcam, or pick another camera."})
            self._put({"type": "status", "state": "stopped"})
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        tracker = HandTracker()
        fps, last_t, failures = 0.0, time.monotonic(), 0
        paused_image: Optional[np.ndarray] = None
        last_rgb: Optional[np.ndarray] = None
        try:
            self._put({"type": "status", "state": "running"})
            while not self._stop_flag.is_set():
                if self.paused.is_set():
                    if paused_image is None and last_rgb is not None:
                        paused_image = last_rgb.copy()
                        cv2.putText(paused_image, "Paused", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                                    (255, 255, 255), 5, cv2.LINE_AA)
                        cv2.putText(paused_image, "Paused", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                                    (37, 99, 235), 2, cv2.LINE_AA)
                    if paused_image is not None:
                        self._put({"type": "frame", "image": paused_image, "hands": -1, "pred": None,
                                   "fps": 0.0, "paused": True})
                    time.sleep(0.1)
                    continue
                paused_image = None

                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures > 30:
                        self._put({"type": "error", "message": "The camera stopped sending pictures. It may "
                                   "have been disconnected. Reconnect it and press Start."})
                        break
                    time.sleep(0.03)
                    continue
                failures = 0

                h, w = frame.shape[:2]
                hands, result = tracker.process(frame)       # always on the raw frame
                pred: Optional[Prediction] = None
                matcher = self.matcher                       # the window may swap it at any time
                if hands and matcher.available:
                    pred = matcher.predict_hands(hands, w / h)
                if self.settings.show_landmarks:
                    tracker.draw(frame, result)
                if self.settings.mirror:
                    frame = cv2.flip(frame, 1)               # display only
                if w > 960:
                    frame = cv2.resize(frame, (960, int(h * 960 / w)))
                last_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                now = time.monotonic()
                dt = now - last_t
                last_t = now
                if dt > 0:
                    fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt
                self._put({"type": "frame", "image": last_rgb, "hands": len(hands), "pred": pred, "fps": fps,
                           "points": hands, "aspect": w / h})
        except Exception as exc:  # keep any tracking problem away from the user as a traceback
            self._put({"type": "error", "message": f"Camera or tracking problem: {exc}"})
        finally:
            cap.release()
            tracker.close()
            self._put({"type": "status", "state": "stopped"})


# ---------------------------------------------------------- settings window
# ---------------------------------------------------------------- widgets
def round_corners(rgb: np.ndarray, radius: int, background) -> None:
    """Blend the four corners of a picture into the background colour, in place."""
    radius = min(radius, rgb.shape[0] // 2, rgb.shape[1] // 2)
    if radius < 1:
        return
    # How much of each pixel in the top left corner lies inside the circle (soft edge, about 1 pixel wide)
    offset = radius - 0.5 - np.arange(radius)
    inside = np.clip(radius + 0.5 - np.hypot(offset[:, None], offset[None, :]), 0, 1)[:, :, None]
    for rows, flip_y in ((slice(None, radius), 1), (slice(-radius, None), -1)):
        for cols, flip_x in ((slice(None, radius), 1), (slice(-radius, None), -1)):
            amount = inside[::flip_y, ::flip_x]
            rgb[rows, cols] = np.rint(rgb[rows, cols] * amount + np.asarray(background) * (1 - amount))


class CameraView(ctk.CTkFrame):
    """The camera picture, scaled to fit, or a message on a dark panel when there is none.

    The panel is hidden while there is a picture: the picture has round corners of its own.
    """

    RADIUS = 12

    def __init__(self, master, **kw):
        super().__init__(master, fg_color=VIDEO_BG, corner_radius=self.RADIUS, **kw)
        self.grid_propagate(False)
        self._panel_visible = True
        self._image = None
        self.aspect = 9 / 16                # height / width of the last picture
        self.message = ctk.CTkLabel(self, text="", text_color=VIDEO_TEXT, font=make_font(16), fg_color="transparent",
                                    pady=2)
        self.message.place(relx=0.5, rely=0.5, anchor="center")

    def show(self, rgb: np.ndarray) -> None:
        self.aspect = rgb.shape[0] / rgb.shape[1]
        box = self.winfo_width(), self.winfo_height()
        if min(box) < 50:
            return
        # winfo gives real pixels, CTkImage wants unscaled ones (they differ on Windows HiDPI screens)
        scaling = self._get_widget_scaling()
        size = fit((rgb.shape[1], rgb.shape[0]), (box[0] / scaling, box[1] / scaling))
        # OpenCV resizes much faster than CTkImage does
        rgb = cv2.resize(rgb, (max(1, round(size[0] * scaling)), max(1, round(size[1] * scaling))),
                         interpolation=cv2.INTER_AREA)
        self._show_panel(False)
        background = self.winfo_rgb(self._apply_appearance_mode(self._bg_color))
        round_corners(rgb, round(self.RADIUS * scaling), [c // 257 for c in background])
        self._image = ctk.CTkImage(light_image=Image.fromarray(rgb), size=size)
        self.message.configure(image=self._image, text="")

    def _show_panel(self, visible: bool) -> None:
        if visible != self._panel_visible:
            self._panel_visible = visible
            self.configure(fg_color=VIDEO_BG if visible else "transparent")

    def show_message(self, text: str) -> None:
        self._show_panel(True)
        self._image = blank_image()
        self.message.configure(image=self._image, text=text)


class DetectPanel(ctk.CTkFrame):
    """Right side of the Detect page: the letter, how long it was held, other matches."""

    def __init__(self, master):
        super().__init__(master, fg_color=SURFACE, corner_radius=12)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        label(self, "Detected letter", 14, MUTED).grid(row=0, column=0, sticky="w", padx=20, pady=(16, 0))
        self.letter = ctk.CTkLabel(self, text="", font=letter_font(150), text_color=ACCENT)
        self.letter.grid(row=1, column=0)
        self.hold_caption = label(self, "Hold to add", 14)
        self.hold_caption.grid(row=2, column=0, sticky="w", padx=20)
        self.hold_bar = bar(self, HOLD, 14)
        self.hold_bar.grid(row=3, column=0, sticky="ew", padx=20, pady=(4, 16))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.grid(row=4, column=0, sticky="ew", padx=20)
        label(row, "Confidence", 13, MUTED).pack(side="left")
        self.confidence = label(row, "0%", 13)
        self.confidence.pack(side="right")
        self.confidence_bar = bar(self, ACCENT, 6)
        self.confidence_bar.grid(row=5, column=0, sticky="ew", padx=20, pady=(2, 12))
        label(self, "Closest letters", 13, MUTED).grid(row=6, column=0, sticky="w", padx=20)
        self.top3 = label(self, "-", 14)
        self.top3.grid(row=7, column=0, sticky="w", padx=20, pady=(0, 16))


class TextStrip(ctk.CTkFrame):
    """Bottom of the Detect page: the written text and its buttons."""

    def __init__(self, master, app: "App"):
        super().__init__(master, fg_color=SURFACE, corner_radius=12)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.box = ctk.CTkTextbox(self, height=84, font=make_font(30, "bold"), fg_color="transparent",
                                  text_color=TEXT, wrap="word")
        self.box.grid(row=0, column=0, sticky="nsew", padx=(12, 8), pady=(10, 0))
        self.box.configure(state="disabled")
        self.empty = label(self, "Letters you sign appear here", 18, MUTED)
        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.grid(row=0, column=1, sticky="n", padx=(0, 16), pady=(12, 0))
        for i, (text, command) in enumerate([("Erase", app.erase), ("Space", app.add_space),
                                             ("Clear", app.reset_text), ("Copy", app.copy_text)]):
            secondary_button(buttons, text, command, width=84).grid(row=i // 2, column=i % 2, padx=3, pady=3)
        self.note = label(self, SHORTCUT_NOTE, 12, MUTED)
        self.note.grid(row=1, column=0, columnspan=2, sticky="w", padx=20, pady=(4, 10))

    def set_text(self, text: str) -> None:
        self.box.configure(state="normal")
        self.box.delete("1.0", "end")
        self.box.insert("1.0", text)
        self.box.see("end")
        self.box.configure(state="disabled")
        if text:
            self.empty.place_forget()
        else:
            self.empty.place(x=20, y=20)


class PracticePanel(ctk.CTkFrame):
    """Right side of the Practise page: the letter to sign and its picture."""

    def __init__(self, master, app: "App"):
        super().__init__(master, fg_color=SURFACE, corner_radius=12)
        self.app = app
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        label(self, "Sign this letter", 14, MUTED).grid(row=0, column=0, sticky="w", padx=20, pady=(16, 0))
        self.target = ctk.CTkLabel(self, text="", font=letter_font(96), text_color=ACCENT)
        self.target.grid(row=1, column=0)
        self.picture = ctk.CTkLabel(self, text="", fg_color="transparent", corner_radius=8)
        self.picture.grid(row=2, column=0)
        self.show_picture = switch(self, "Show picture", self.refresh_picture, 13)
        self.show_picture.select()
        self.show_picture.grid(row=3, column=0, sticky="w", padx=20, pady=(4, 8))
        self.sign = label(self, "Your sign: -", 14)
        self.sign.grid(row=4, column=0, sticky="w", padx=20)
        self.hold_bar = bar(self, HOLD, 14)
        self.hold_bar.grid(row=5, column=0, sticky="ew", padx=20, pady=(4, 20))

    def set_target(self, letter: Optional[str]) -> None:
        self.target.configure(text=letter or "")
        self.refresh_picture()

    def refresh_picture(self) -> None:
        letter = self.target.cget("text")
        image = self.app.letter_picture(letter, 190) if self.show_picture.get() else None
        self._image = image or blank_image()
        self.picture.configure(image=self._image)


class PracticeStrip(ctk.CTkFrame):
    """Bottom of the Practise page: score, message and buttons."""

    def __init__(self, master, app: "App"):
        super().__init__(master, fg_color=SURFACE, corner_radius=12)
        self.columnconfigure(2, weight=1)
        self.rowconfigure((0, 1), weight=1)
        self.values: Dict[str, ctk.CTkLabel] = {}
        for col, name in enumerate(("Score", "Streak", "Best streak")):
            box = ctk.CTkFrame(self, fg_color="transparent")
            box.grid(row=0, column=col, padx=(20, 12), pady=(12, 0), sticky="w")
            label(box, name, 13, MUTED).pack(anchor="w")
            self.values[name] = label(box, "0", 28, TEXT, "bold")
            self.values[name].pack(anchor="w")
        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.grid(row=1, column=0, columnspan=3, sticky="ew", padx=20, pady=(4, 12))
        bottom.columnconfigure(0, weight=1)
        self.message = label(bottom, "Press Start practice, then copy the letter you see.", 14, MUTED,
                             wraplength=290, justify="left", anchor="w")
        self.message.grid(row=0, column=0, sticky="ew")
        self.skip = secondary_button(bottom, "Skip", app.skip_practice, width=80, state="disabled")
        self.skip.grid(row=0, column=1, padx=(8, 6))
        self.start = primary_button(bottom, "Start practice", app.toggle_practice, width=140)
        self.start.grid(row=0, column=2)

    def set_stats(self, practice: PracticeSession) -> None:
        for name, value in (("Score", practice.score), ("Streak", practice.streak),
                            ("Best streak", practice.best_streak)):
            self.values[name].configure(text=str(value))


class AlphabetPage(ctk.CTkFrame):
    """All 26 signs as tiles. Click one to see it larger, check its examples and record your own.

    While recording, the camera takes the place of the tiles.
    """

    def __init__(self, master, app: "App"):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.selected = "A"
        self.recorder: Optional[Recorder] = None
        self._tile_width = 0
        self._resize_job: Optional[str] = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.grid_box = ctk.CTkFrame(self, fg_color="transparent")
        self.grid_box.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.grid_box.columnconfigure(tuple(range(CHART_COLS)), weight=1, uniform="tile")
        self.grid_box.rowconfigure((0, 1, 2, 3), weight=1, uniform="tile")
        self.tiles: Dict[str, dict] = {}
        for i, letter in enumerate(LETTERS):
            tile = ctk.CTkFrame(self.grid_box, fg_color=PAPER, corner_radius=10, border_width=2, border_color=LINE)
            tile.grid(row=i // CHART_COLS, column=i % CHART_COLS, sticky="nsew", padx=3, pady=3)
            tile.grid_propagate(False)
            tile.columnconfigure(0, weight=1)
            tile.rowconfigure(0, weight=1)
            picture = ctk.CTkLabel(tile, text="")
            picture.grid(row=0, column=0, padx=4, pady=(5, 0))
            name = ctk.CTkLabel(tile, text=letter, font=letter_font(20), text_color=ON_PAPER, height=22, pady=2)
            name.grid(row=1, column=0)
            state = ctk.CTkLabel(tile, text="", font=make_font(11), text_color=AMBER_ON_PAPER, height=14, pady=2)
            state.grid(row=2, column=0, pady=(0, 6))
            for widget in (tile, picture, name, state):
                widget.bind("<Button-1>", lambda e, c=letter: self.select(c))
                widget.configure(cursor="hand2")
            self.tiles[letter] = {"tile": tile, "picture": picture, "state": state}

        self.recording = card(self)
        self.recording.columnconfigure(0, weight=1)
        self.recording.rowconfigure(0, weight=1)
        self.camera = CameraView(self.recording)
        self.camera.grid(row=0, column=0, sticky="nsew", padx=12, pady=(12, 8))
        self.step = label(self.recording, "", 30, TEXT, "bold")
        self.step.grid(row=1, column=0, sticky="w", padx=20)
        self.hint = label(self.recording, "", 15, MUTED, anchor="w", justify="left", wraplength=560)
        self.hint.grid(row=2, column=0, sticky="ew", padx=20)
        self.record_bar = bar(self.recording, HOLD, 14)
        self.record_bar.grid(row=3, column=0, sticky="ew", padx=20, pady=(8, 20))

        detail = card(self, width=270)
        detail.grid(row=0, column=1, sticky="ns")
        detail.grid_propagate(False)
        detail.columnconfigure(0, weight=1)
        detail.rowconfigure(5, weight=1)
        self.title = ctk.CTkLabel(detail, text="", font=letter_font(64), text_color=ACCENT)
        self.title.grid(row=0, column=0, pady=(16, 4))
        self.picture = ctk.CTkLabel(detail, text="", corner_radius=8)
        self.picture.grid(row=1, column=0, padx=20)
        self.counts = label(detail, "", 14, justify="left", anchor="w", wraplength=230)
        self.counts.grid(row=2, column=0, sticky="ew", padx=20, pady=(16, 0))
        self.advice = label(detail, "", 13, MUTED, justify="left", anchor="w", wraplength=230)
        self.advice.grid(row=3, column=0, sticky="ew", padx=20, pady=(8, 0))
        self.record_button = primary_button(detail, "Record", self.toggle_recording)
        self.record_button.grid(row=4, column=0, sticky="ew", padx=20, pady=(12, 0))
        self.full = secondary_button(detail, "Open full chart", app.open_chart_large)
        self.full.grid(row=6, column=0, sticky="ew", padx=20, pady=16)
        self.grid_box.bind("<Configure>", self._on_resize)
        self.refresh()

    def refresh(self) -> None:
        """Update which letters have examples."""
        self.examples = self.app.matcher.counts() if self.app.matcher.available else {}
        for letter, parts in self.tiles.items():
            missing = "Not yet" if letter in self.app.language.unsupported else "No examples"
            parts["state"].configure(text="" if letter in self.examples else missing)
        self.select(self.selected)

    def change_language(self) -> None:
        """New chart pictures and example counts."""
        self._tile_width = 0
        self.fit_pictures()
        self.refresh()

    def select(self, letter: str) -> None:
        self.tiles[self.selected]["tile"].configure(border_color=LINE)
        self.selected = letter
        self.tiles[letter]["tile"].configure(border_color=HOLD)
        self.title.configure(text=letter)
        language = self.app.language
        self._image = self.app.letter_picture(letter, 220) or blank_image()
        self.picture.configure(image=self._image, text="" if self.app.chart is not None else
                               f"Chart not found. Put it at\nassets/{language.chart_path.name}")
        if self.app.chart is None:
            self.full.grid_remove()
        else:
            self.full.grid()
        if letter in language.unsupported:
            self.counts.configure(text="Not supported yet", text_color=AMBER)
            self.advice.configure(text="This sign moves. The app compares single frames, so it would confuse it with "
                                       "another letter.", text_color=MUTED)
            self.record_button.grid_remove()
            return
        self.record_button.grid()
        dataset, own = self.examples.get(letter, (0, 0))
        if dataset or own:
            self.counts.configure(text=f"{dataset} dataset examples\n{own} of your own", text_color=TEXT)
            advice = "" if own else "Recording this sign yourself makes it more accurate for your hands. "
        else:
            self.counts.configure(text="No examples, so it can't be detected yet", text_color=AMBER)
            advice = "Record it with your camera. It takes about 10 seconds. "
        if letter in language.moving:
            advice += "This sign moves. The app compares single frames, so it may be less reliable."
        self.advice.configure(text=advice, text_color=MUTED)
        self.record_button.configure(text="Record again" if own else "Record")

    # ------------------------------------------------------------- recording
    def toggle_recording(self) -> None:
        if self.recorder is not None:
            self.stop_recording("Recording cancelled. Nothing was saved.")
            return
        letter = self.selected
        own = self.examples.get(letter, (0, 0))[1]
        if own and not messagebox.askyesno("Record again", f"Replace your {own} examples of {letter} with new ones?",
                                           parent=self):
            return
        self.app.make_camera_live()         # before the recorder exists: a camera restart cancels recordings
        self.recorder = Recorder(letter, self.app.language.hands_for(letter))
        self.record_button.configure(text="Cancel")
        self.camera.show_message("Starting camera...")
        self._show_step()
        self.grid_box.grid_remove()
        self.recording.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

    def stop_recording(self, message: str = "", color=MUTED) -> None:
        """Back to the tiles, with a message in the side panel."""
        if self.recorder is None:
            return
        self.recorder = None
        self.recording.grid_remove()
        self.grid_box.grid()
        self.select(self.selected)
        if message:
            self.advice.configure(text=message, text_color=color)

    def on_frame(self, msg: dict) -> None:
        """One camera frame while recording."""
        recorder = self.recorder
        state = recorder.update(msg.get("points", []), msg.get("aspect", 1.0), time.monotonic())
        if state == "done":
            self._save(recorder)
        elif state == "failed":
            hands = "one hand" if recorder.hands_needed == 1 else "both hands"
            self.stop_recording(f"Nothing was saved, because the camera could not see {hands} clearly. "
                                "Try better light, or move back a little.", AMBER)
        else:
            self._show_step(msg["hands"])

    def _save(self, recorder: Recorder) -> None:
        letter = recorder.letter
        try:
            store_recording(self.app.language.user_templates, letter, recorder.samples,
                            datetime.now().strftime("session_%Y%m%d_%H%M"))
        except (OSError, ValueError, KeyError) as exc:
            self.stop_recording(f"Could not save the recording: {exc}", RED)
            return
        self.app.reload_templates()
        self.stop_recording(f"Saved {len(recorder.samples)} examples of {letter}. You can use it now.", GREEN)

    def _show_step(self, n_hands: int = -1) -> None:
        recorder, one = self.recorder, self.recorder.hands_needed == 1
        hint = f"Copy the sign for {recorder.letter} with {'one hand' if one else 'both hands'}."
        if recorder.state == "waiting":
            step = "Starting camera..."
        elif recorder.state == "countdown":
            step = f"Get ready: {recorder.seconds_left}"
        else:
            step = f"Recording {len(recorder.samples)} of {recorder.wanted}"
            if n_hands != recorder.hands_needed:
                hint = "Show only one hand." if one else "Show both hands."
            elif recorder.letter in self.app.language.moving:
                hint = "Repeat the movement until the bar is full."
            else:
                hint = f"Hold the sign and move your {'hand' if one else 'hands'} slightly."
        self.app._set_label(self.step, "record_step", text=step)
        self.app._set_label(self.hint, "record_hint", text=hint)
        self.record_bar.set(recorder.progress)

    def _on_resize(self, _event) -> None:
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(60, self.fit_pictures)

    def fit_pictures(self) -> None:
        """Size the tile pictures to the space there is."""
        self._resize_job = None
        scaling = self._get_widget_scaling()
        tile_w = self.grid_box.winfo_width() / scaling / CHART_COLS - 22
        tile_h = self.grid_box.winfo_height() / scaling / 4 - 66
        width = int(min(tile_w, tile_h * 1.28))
        if width < 20 or width == self._tile_width:
            return
        self._tile_width = width
        for letter, parts in self.tiles.items():
            parts["image"] = self.app.letter_picture(letter, width) or blank_image()
            parts["picture"].configure(image=parts["image"])


class SettingsPage(ctk.CTkFrame):
    """Sliders and switches beside a live preview. Changes are saved straight away."""

    def __init__(self, master, app: "App"):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self._sliders: Dict[str, tuple] = {}
        self._switches: Dict[str, ctk.CTkSwitch] = {}
        self.columnconfigure((0, 1), weight=1, uniform="half")
        self.rowconfigure(0, weight=1)

        self.form = ctk.CTkScrollableFrame(self, fg_color=SURFACE, corner_radius=12)
        self.form.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.form.columnconfigure(0, weight=1)
        self._row = 0
        self._heading("Detection")
        self._add_slider("hold_time", "Hold time", "How long to hold a sign before it is added",
                         0.3, 2.5, 22, lambda v: f"{v:.1f} s")
        self._add_slider("threshold", "Confidence needed", "Raise it if wrong letters are added",
                         0.5, 0.99, 49, lambda v: f"{v * 100:.0f}%")
        self._add_slider("max_distance", "Match distance", "Higher accepts looser matches",
                         0.5, 3.0, 50, lambda v: f"{v:.2f}")
        self._add_slider("smoothing", "Smoothing", "More frames means steadier but slower",
                         1, 15, 14, lambda v: f"{int(round(v))} frames")
        self._heading("Typing")
        self._add_switch("auto_space", "Add a space when your hands are gone")
        self._add_slider("auto_space_delay", "Delay before the space", "", 1.0, 5.0, 8, lambda v: f"{v:.1f} s")
        self._heading("Camera picture")
        self._add_switch("show_landmarks", "Show hand points")
        self._add_switch("mirror", "Mirror the picture")
        self._heading("Appearance")
        self.appearance = Segments(self.form, [a.capitalize() for a in APPEARANCES], self._on_appearance)
        self.appearance.grid(row=self._next(), column=0, columnspan=2, sticky="w", padx=16, pady=(6, 0))
        secondary_button(self.form, "Reset to defaults", self._reset, width=160).grid(
            row=self._next(), column=0, columnspan=2, sticky="w", padx=16, pady=(28, 16))

        side = card(self)
        side.grid(row=0, column=1, sticky="new", padx=(6, 0))
        side.columnconfigure(0, weight=1)
        label(side, "Preview", 16, TEXT, "bold").grid(row=0, column=0, sticky="w", padx=16, pady=(14, 6))
        self.camera = CameraView(side, height=250)
        self.camera.grid(row=1, column=0, sticky="ew", padx=16)
        self.preview = label(side, "", 14, justify="left", anchor="w")
        self.preview.grid(row=2, column=0, sticky="ew", padx=16, pady=(10, 0))
        label(side, "Try a sign to see what your changes do. Nothing is added to your text here.", 13, MUTED,
              justify="left", anchor="w", wraplength=340).grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 16))
        self.set_preview(None, 0.0, None)
        self._refresh()

    def _next(self) -> int:
        self._row += 1
        return self._row

    def _heading(self, text: str) -> None:
        label(self.form, text, 16, TEXT, "bold").grid(row=self._next(), column=0, columnspan=2, sticky="w", padx=16,
                                                      pady=(10 if self._row == 1 else 26, 0))

    def _add_slider(self, key, text, hint, lo, hi, steps, fmt) -> None:
        row = self._next()
        label(self.form, text, 14, anchor="w").grid(row=row, column=0, sticky="w", padx=16, pady=(12, 0))
        value_label = label(self.form, "", 14)
        value_label.grid(row=row, column=1, sticky="e", padx=16, pady=(12, 0))
        if hint:
            label(self.form, hint, 12, MUTED, height=18).grid(row=self._next(), column=0, columnspan=2, sticky="w",
                                                              padx=16)
        slider = ctk.CTkSlider(self.form, from_=lo, to=hi, number_of_steps=steps, progress_color=ACCENT,
                               fg_color=LINE, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
                               command=lambda v, k=key: self._on_slider(k, v))
        slider.grid(row=self._next(), column=0, columnspan=2, sticky="ew", padx=12, pady=(4, 0))
        self._sliders[key] = (slider, value_label, fmt)

    def _add_switch(self, key, text) -> None:
        sw = switch(self.form, text, lambda: self._on_switch(key))
        sw.grid(row=self._next(), column=0, columnspan=2, sticky="w", padx=16, pady=(12, 0))
        self._switches[key] = sw

    def _on_slider(self, key: str, value: float) -> None:
        if key == "smoothing":
            value = int(round(value))
        setattr(self.app.settings, key, value)
        self.app.apply_settings()
        _, value_label, fmt = self._sliders[key]
        value_label.configure(text=fmt(value))

    def _on_switch(self, key: str) -> None:
        setattr(self.app.settings, key, bool(self._switches[key].get()))
        self.app.apply_settings()

    def _on_appearance(self, choice: str) -> None:
        self.app.settings.appearance = choice.lower()
        self.app.apply_settings()

    def _refresh(self) -> None:
        for key, (slider, value_label, fmt) in self._sliders.items():
            value = getattr(self.app.settings, key)
            slider.set(value)
            value_label.configure(text=fmt(value))
        for key, sw in self._switches.items():
            sw.select() if getattr(self.app.settings, key) else sw.deselect()
        self.appearance.choose(self.app.settings.appearance.capitalize())

    def _reset(self) -> None:
        defaults = Settings()
        for f in fields(Settings):
            if f.name not in ("camera_index", "language"):
                setattr(self.app.settings, f.name, getattr(defaults, f.name))
        self.app.apply_settings()
        self._refresh()

    def set_preview(self, letter: Optional[str], conf: float, pred: Optional[Prediction]) -> None:
        text = f"Letter: {letter or '-'}     Confidence: {conf * 100:.0f}%     Distance: "
        text += f"{pred.distance:.2f}" if pred is not None and np.isfinite(pred.distance) else "-"
        if self.preview.cget("text") != text:
            self.preview.configure(text=text)


# ------------------------------------------------------------------- main app
class App(ctk.CTk):
    def __init__(self, autostart: bool = True, scan_cameras: bool = True):
        self.settings = Settings.load(SETTINGS_PATH)
        ctk.set_appearance_mode(self.settings.appearance)
        super().__init__()
        self.title("Sign Language Detector")
        self.geometry("1280x820")
        self.minsize(1100, 720)
        self.configure(fg_color=CANVAS)

        self.language = LANGUAGES[self.settings.language]
        self.matcher, self.model_message = self._load_matcher()
        self.smoother = Smoother(self.settings.smoothing)
        self.hold = HoldToAdd()
        self.practice: Optional[PracticeSession] = None
        self.practice_hold: Optional[HoldToAdd] = None
        self._next_target_job: Optional[str] = None      # set while "Correct" is shown
        self.text = ""
        self.queue: "queue.Queue" = queue.Queue(maxsize=4)
        self.worker: Optional[DetectorWorker] = None
        self.cam_state = "stopped"
        self.error_message = ""
        self.page = ""
        self.chart = self._load_chart()
        self._autostart = autostart
        self._cache: Dict[str, object] = {}

        self._build_ui()
        self.show_page("Detect")
        self.apply_settings()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._refresh_text()
        self._refresh_banner()
        self._show_placeholder("Looking for cameras..." if scan_cameras else "Camera stopped")
        self._set_status("Looking for cameras..." if scan_cameras else "Camera stopped", GRAY)
        if scan_cameras:
            threading.Thread(target=self._scan_cameras, daemon=True).start()
        self.after(15, self._poll)

    # ------------------------------------------------------------- setup
    def _load_matcher(self):
        try:
            matcher = TemplateMatcher.from_files([self.language.external_templates, self.language.user_templates],
                                                 reject_distance=self.settings.max_distance,
                                                 single_hand=self.language.single_hand,
                                                 temperature=self.language.temperature)
        except ValueError as exc:
            return TemplateMatcher(), str(exc)
        if not matcher.available:
            return matcher, (f"No templates found for {self.language.name}. Run {self.language.importer}, or record "
                             "letters on the Alphabet page. Predictions are disabled until then.")
        return matcher, ""

    def set_language(self, code: str) -> None:
        """Switch sign language. The written text is kept, a practice session ends."""
        if code == self.language.code:
            return
        self.alphabet_page.stop_recording()
        if self.practice is not None:
            self.toggle_practice()
        self.language = LANGUAGES[code]
        self.settings.language = code
        self.settings.save(SETTINGS_PATH)
        self.language_choice.choose(code.upper())
        self.chart = self._load_chart()
        self.reload_templates()
        self.alphabet_page.change_language()
        self._clear_detection()

    def reload_templates(self) -> None:
        """Use new recordings straight away, without a restart."""
        # A new matcher, because the camera thread may be using the old one right now.
        self.matcher, self.model_message = self._load_matcher()
        if self.worker is not None:
            self.worker.matcher = self.matcher
        if self.practice is not None:
            self.practice.available = self.matcher.classes
        self._refresh_banner()
        self.alphabet_page.refresh()

    def _load_chart(self) -> Optional[Image.Image]:
        try:
            return Image.open(self.language.chart_path).convert("RGB")
        except OSError:
            return None

    def letter_picture(self, letter: str, width: int) -> Optional[ctk.CTkImage]:
        """The sign for one letter, cut out of the chart (None without a chart)."""
        if self.chart is None:
            return None
        box = chart_picture_box(letter, *self.chart.size, self.language.chart_box)
        if box is None:
            return None
        picture = self.chart.crop(box)
        size = (width, max(1, int(width * picture.height / picture.width)))
        # Twice the size keeps it sharp on Retina screens.
        return paper_image(picture.resize((size[0] * 2, size[1] * 2), Image.LANCZOS), size)

    def _build_ui(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_sidebar()

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=0, column=1, sticky="nsew", padx=16, pady=16)
        content.columnconfigure(0, weight=1)
        content.rowconfigure(1, weight=1)
        self.banner = label(content, "", 14, anchor="w", justify="left", wraplength=850)
        self.banner.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        # Detect and Practise share the camera, so switching between them is instant.
        self.live = ctk.CTkFrame(content, fg_color="transparent")
        self.live.columnconfigure(0, weight=1)
        self.live.columnconfigure(1, minsize=SIDE_PANEL)
        self.live.rowconfigure(2, weight=1)
        self.live.bind("<Configure>", lambda e: self._fit_camera())
        self.camera = CameraView(self.live)
        self.camera.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        status = ctk.CTkFrame(self.live, fg_color="transparent")
        status.grid(row=1, column=0, sticky="ew", padx=(4, 16), pady=(6, 8))
        self.dot = ctk.CTkFrame(status, width=12, height=12, corner_radius=6, fg_color=GRAY)
        self.dot.pack(side="left", padx=(0, 8))
        self.status_label = label(status, "", 14)
        self.status_label.pack(side="left")
        self.fps_label = label(status, "FPS: -", 13, MUTED)
        self.fps_label.pack(side="right")

        self.detect_panel = DetectPanel(self.live)
        self.text_strip = TextStrip(self.live, self)
        self.practice_panel = PracticePanel(self.live, self)
        self.practice_strip = PracticeStrip(self.live, self)
        self.alphabet_page = AlphabetPage(content, self)
        self.settings_page = SettingsPage(content, self)

    def _build_sidebar(self) -> None:
        side = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=0, width=190)
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        side.columnconfigure(0, weight=1)
        side.rowconfigure(len(PAGES) + 2, weight=1)
        label(side, "Sign Language\nDetector", 18, TEXT, "bold", justify="left").grid(
            row=0, column=0, sticky="w", padx=20, pady=(22, 12))
        self.language_choice = Segments(side, [code.upper() for code in LANGUAGES],
                                        lambda choice: self.set_language(choice.lower()), dynamic_resizing=False)
        self.language_choice.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 16))
        self.language_choice.choose(self.language.code.upper())
        self.nav: Dict[str, ctk.CTkButton] = {}
        for i, page in enumerate(PAGES):
            button = ctk.CTkButton(side, text=page, anchor="w", height=42, corner_radius=8, font=make_font(15),
                                   command=lambda p=page: self.show_page(p))
            button.grid(row=i + 2, column=0, sticky="ew", padx=12, pady=2)
            self.nav[page] = button

        controls = ctk.CTkFrame(side, fg_color="transparent")
        controls.grid(row=len(PAGES) + 3, column=0, sticky="ew", padx=16, pady=16)
        controls.columnconfigure((0, 1), weight=1, uniform="half")
        label(controls, "Camera", 13, MUTED).grid(row=0, column=0, columnspan=2, sticky="w")
        self.camera_menu = ctk.CTkOptionMenu(controls, values=["Camera 0"], command=self._on_camera_choice,
                                             fg_color=CANVAS, button_color=CANVAS, button_hover_color=HOVER,
                                             text_color=TEXT, dropdown_fg_color=SURFACE, dropdown_text_color=TEXT,
                                             dropdown_hover_color=HOVER, font=make_font(13), height=34)
        self.camera_menu.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 8))
        self.start_button = primary_button(controls, "Start", self.toggle_camera, width=60)
        self.start_button.grid(row=2, column=0, sticky="ew", padx=(0, 3))
        self.pause_button = secondary_button(controls, "Pause", self.toggle_pause, width=60, state="disabled")
        self.pause_button.grid(row=2, column=1, sticky="ew", padx=(3, 0))

    def _bind_keys(self) -> None:
        def on_detect(action):
            return lambda e: action() if self.page == "Detect" else None

        self.bind("<BackSpace>", on_detect(self.erase))
        self.bind("<space>", on_detect(self.add_space))
        self.bind("<Escape>", lambda e: self._on_escape())
        modifier = "Command" if sys.platform == "darwin" else "Control"
        for i, page in enumerate(PAGES):
            self.bind(f"<{modifier}-Key-{i + 1}>", lambda e, p=page: self.show_page(p))

    def _on_escape(self) -> None:
        if self.page == "Detect":
            self.reset_text()
        elif self.alphabet_page.recorder is not None:
            self.alphabet_page.toggle_recording()

    # ----------------------------------------------------------------- pages
    def show_page(self, page: str) -> None:
        """Switch page. Only Detect adds letters to the text, only Practise scores."""
        if page == self.page:
            return
        self.page = page
        self.alphabet_page.stop_recording()
        for name, button in self.nav.items():
            on = name == page
            button.configure(fg_color=ACCENT if on else "transparent", text_color=ON_ACCENT if on else TEXT,
                             hover_color=ACCENT_HOVER if on else HOVER)
        for widget in (self.live, self.alphabet_page, self.settings_page, self.detect_panel, self.text_strip,
                       self.practice_panel, self.practice_strip):
            widget.grid_remove()
        if page in ("Detect", "Practise"):
            self.live.grid(row=1, column=0, sticky="nsew")
            panel, strip = ((self.detect_panel, self.text_strip) if page == "Detect"
                            else (self.practice_panel, self.practice_strip))
            panel.grid(row=0, column=1, rowspan=3, sticky="nsew")
            strip.grid(row=2, column=0, sticky="nsew", padx=(0, 12))
        else:
            (self.alphabet_page if page == "Alphabet" else self.settings_page).grid(row=1, column=0, sticky="nsew")
        self._clear_detection()             # a half-held sign must not carry over to the next page

    # --------------------------------------------------------- small helpers
    def _set_label(self, widget, key: str, **kwargs) -> None:
        """Configure a widget only when the value changed (avoids needless redraws)."""
        if self._cache.get(key) != kwargs:
            self._cache[key] = kwargs
            widget.configure(**kwargs)

    def _set_status(self, text: str, color) -> None:
        self._set_label(self.status_label, "status_text", text=text)
        self._set_label(self.dot, "status_dot", fg_color=color)

    def _refresh_banner(self) -> None:
        text, color = (self.error_message, RED) if self.error_message else (self.model_message, AMBER)
        self.banner.configure(text=text, text_color=color)
        if text:
            self.banner.grid()
        else:
            self.banner.grid_remove()

    # ----------------------------------------------------------- camera control
    def _scan_cameras(self) -> None:
        self.queue.put({"type": "cameras", "list": list_cameras()})

    def _on_cameras(self, found: List[int]) -> None:
        if not found:
            self.camera_menu.configure(values=["No camera"])
            self.camera_menu.set("No camera")
            self.error_message = ("No camera found. Check that a webcam is connected and not used by another app, "
                                  "then restart the program.")
            self._refresh_banner()
            self._set_status("Camera stopped", GRAY)
            self._show_placeholder("No camera found")
            return
        self.camera_menu.configure(values=[f"Camera {i}" for i in found])
        if self.settings.camera_index not in found:
            self.settings.camera_index = found[0]
        self.camera_menu.set(f"Camera {self.settings.camera_index}")
        if self.worker is None:
            self._set_status("Camera stopped", GRAY)
            self._show_placeholder("Camera stopped")
            if self._autostart:
                self.start_camera()

    def _on_camera_choice(self, choice: str) -> None:
        if not choice.startswith("Camera "):
            return
        self.settings.camera_index = int(choice.split()[1])
        self.settings.save(SETTINGS_PATH)
        if self.worker is not None:
            self.start_camera()

    def toggle_camera(self) -> None:
        if self.worker is None:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self) -> None:
        self.stop_camera()
        self.error_message = ""
        self._refresh_banner()
        self.worker = DetectorWorker(self.settings.camera_index, self.matcher, self.settings, self.queue)
        self.worker.start()
        self.start_button.configure(text="Stop")
        self.pause_button.configure(state="normal", text="Pause")
        self._set_status("Starting camera...", AMBER)
        self._show_placeholder("Starting camera...")

    def make_camera_live(self) -> None:
        """Start the camera, or resume it when paused."""
        if self.worker is None:
            self.start_camera()
        elif self.worker.paused.is_set():
            self.toggle_pause()

    def stop_camera(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.stop()
            worker.join(timeout=2.0)
        self._show_stopped()

    def _show_stopped(self) -> None:
        self.start_button.configure(text="Start")
        self.pause_button.configure(state="disabled", text="Pause")
        self.cam_state = "stopped"
        self._set_status("Camera stopped", GRAY)
        self._set_label(self.fps_label, "fps", text="FPS: -")
        self.alphabet_page.stop_recording("The camera stopped, so nothing was saved.", AMBER)
        self._show_placeholder("Camera stopped")
        self._clear_detection()

    def toggle_pause(self) -> None:
        if self.worker is None:
            return
        if self.worker.paused.is_set():
            self.worker.paused.clear()
            self.pause_button.configure(text="Pause")
            self.smoother.reset()
        else:
            self.worker.paused.set()
            self.alphabet_page.stop_recording("Paused, so nothing was saved.")
            self.pause_button.configure(text="Resume")
            self._set_status("Paused", AMBER)
            self._clear_detection()

    def _show_placeholder(self, text: str) -> None:
        self.camera.show_message(text)
        self.settings_page.camera.show_message(text)

    # --------------------------------------------------------------- polling
    def _poll(self) -> None:
        self._drain()
        self.after(15, self._poll)

    def _drain(self) -> None:
        latest = None
        while True:
            try:
                msg = self.queue.get_nowait()
            except queue.Empty:
                break
            kind = msg.get("type")
            if kind == "frame":
                paused_now = self.worker is not None and self.worker.paused.is_set()
                if paused_now and not msg.get("paused"):
                    continue          # a live frame queued just before Pause was pressed: ignore it
                latest = msg["image"]
                if not msg.get("paused"):
                    self._on_result(msg)
            elif kind == "status":
                self._on_state(msg["state"])
            elif kind == "error":
                self.error_message = msg["message"]
                self._refresh_banner()
            elif kind == "cameras":
                self._on_cameras(msg["list"])
        if latest is not None:
            self._show_frame(latest)

    def _on_state(self, state: str) -> None:
        self.cam_state = state
        if state == "starting":
            self._set_status("Starting camera...", AMBER)
        elif state == "stopped" and self.worker is not None and not self.worker.is_alive():
            # The worker ended by itself (for example the camera was unplugged).
            self.worker = None
            self._show_stopped()

    def _show_frame(self, rgb: np.ndarray) -> None:
        if self.page == "Settings":
            self.settings_page.camera.show(rgb)
        elif self.page == "Alphabet":
            if self.alphabet_page.recorder is not None:
                self.alphabet_page.camera.show(rgb)
        else:
            self.camera.show(rgb)
            self._fit_camera()

    def _fit_camera(self) -> None:
        """Give the camera the shape of its picture, and the rest of the height to the strip below it."""
        scaling = self._get_window_scaling()
        width = self.live.winfo_width() / scaling - SIDE_PANEL - 12
        room = self.live.winfo_height() / scaling - STRIP_MIN
        if width > 50 and room > 50:
            self._set_label(self.camera, "camera_height", height=round(min(width * self.camera.aspect, room)))

    # ------------------------------------------------------- detection result
    def _on_result(self, msg: dict) -> None:
        n_hands: int = msg["hands"]
        pred: Optional[Prediction] = msg["pred"]
        self._set_label(self.fps_label, "fps", text=f"FPS: {msg['fps']:.0f}")
        letter, conf = self.smoother.update(pred if n_hands > 0 else None)
        now = time.monotonic()
        self._update_status(n_hands, letter, conf)

        if self.page == "Settings":
            self.settings_page.set_preview(letter, conf, pred)
        elif self.page == "Alphabet":
            if self.alphabet_page.recorder is not None:
                self.alphabet_page.on_frame(msg)
        elif self.page == "Practise":
            self._set_label(self.practice_panel.sign, "pr_sign", text=f"Your sign: {letter or '-'}")
            if self.practice_hold is not None and self._next_target_job is None:
                event = self.practice_hold.update(letter, conf, now, n_hands > 0)
                self.practice_panel.hold_bar.set(self.practice_hold.progress)
                if event is not None and event.kind == "letter":
                    self._practice_success()
        elif self.page == "Detect":
            event = self.hold.update(letter, conf, now, n_hands > 0)
            self._update_detected(letter, conf, pred)
            if event is not None:
                self.text += event.letter if event.kind == "letter" else " "
                self._refresh_text()

    def _update_detected(self, letter, conf, pred) -> None:
        panel = self.detect_panel
        self._set_label(panel.letter, "letter", text=letter or "")
        self._set_label(panel.confidence, "conf_text", text=f"{conf * 100:.0f}%")
        panel.confidence_bar.set(conf)
        panel.hold_bar.set(self.hold.progress)
        caption = "Added. Relax your hands to repeat it" if self.hold.blocked else "Hold to add"
        self._set_label(panel.hold_caption, "hold_caption", text=caption)
        top = "     ".join(f"{c}  {p * 100:.0f}%" for c, p in pred.top3) if pred is not None and pred.top3 else "-"
        self._set_label(panel.top3, "top3", text=top)

    def _update_status(self, n_hands: int, letter, conf) -> None:
        if n_hands == 0:
            self._set_status("No hands detected", AMBER)
        elif n_hands == 1 and not self.language.single_hand:
            text = "1 hand detected"
            if self.matcher.available and (letter is None or conf < self.settings.threshold):
                text += ". Show both hands for best results"
            self._set_status(text, AMBER)
        else:
            self._set_status("1 hand detected" if n_hands == 1 else f"{n_hands} hands detected", GREEN)

    def _clear_detection(self) -> None:
        self.smoother.reset()
        self.hold.reset()
        self.hold.set_text_state(self.text)
        if self.practice_hold is not None:
            self.practice_hold.reset()
        self._update_detected(None, 0.0, None)
        self._set_label(self.practice_panel.sign, "pr_sign", text="Your sign: -")
        self.practice_panel.hold_bar.set(0)
        self.settings_page.set_preview(None, 0.0, None)

    # ------------------------------------------------------------- text
    def _refresh_text(self) -> None:
        self.text_strip.set_text(self.text)
        self.hold.set_text_state(self.text)

    def erase(self) -> None:
        if self.text:
            self.text = self.text[:-1]
            self._refresh_text()

    def add_space(self) -> None:
        self.text += " "
        self._refresh_text()

    def reset_text(self) -> None:
        if not self.text:
            return
        if len(self.text) > 15 and not messagebox.askyesno("Clear text", "Clear all detected text?", parent=self):
            return
        self.text = ""
        self._refresh_text()

    def copy_text(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.text)
        self._set_label(self.text_strip.note, "note", text="Copied", text_color=GREEN)
        self.after(1500, lambda: self._set_label(self.text_strip.note, "note", text=SHORTCUT_NOTE, text_color=MUTED))

    # ---------------------------------------------------------- practice mode
    def toggle_practice(self) -> None:
        strip = self.practice_strip
        self._cancel_next_target()
        if self.practice is not None:
            strip.message.configure(text=f"Finished with a score of {self.practice.score}.", text_color=MUTED)
            self.practice = None
            self.practice_hold = None
            strip.start.configure(text="Start practice")
            strip.skip.configure(state="disabled")
            self.practice_panel.set_target(None)
            self._clear_detection()
            return
        letters = self.matcher.classes if self.matcher.available else []
        if not letters:
            strip.message.configure(text="No letters to practise yet. Record some on the Alphabet page first.",
                                    text_color=AMBER)
            return
        self.practice = PracticeSession(letters)
        strip.start.configure(text="Stop practice")
        strip.skip.configure(state="normal")
        strip.set_stats(self.practice)
        self._new_practice_target()

    def _cancel_next_target(self) -> None:
        if self._next_target_job is not None:
            self.after_cancel(self._next_target_job)
            self._next_target_job = None

    def _new_practice_target(self) -> None:
        self._cancel_next_target()
        if self.practice is None:
            return
        target = self.practice.next_target()
        self.practice_hold = HoldToAdd(self.settings.hold_time, self.settings.threshold, only_letter=target)
        self.practice_panel.set_target(target)
        self.practice_strip.message.configure(text=PRACTICE_HINT, text_color=MUTED)
        self._clear_detection()

    def _practice_success(self) -> None:
        self.practice.succeed()
        self.practice_strip.set_stats(self.practice)
        self.practice_strip.message.configure(text="Correct", text_color=GREEN)
        self.practice_panel.hold_bar.set(1)
        self._next_target_job = self.after(1200, self._new_practice_target)

    def skip_practice(self) -> None:
        if self.practice is None:
            return
        if self._next_target_job is None:       # skipping the "Correct" pause does not cost the streak
            self.practice.skip()
            self.practice_strip.set_stats(self.practice)
        self._new_practice_target()

    # --------------------------------------------------------------- settings
    def apply_settings(self) -> None:
        s = self.settings.clamp()
        self.smoother.resize(s.smoothing)
        for h in (self.hold, self.practice_hold):
            if h is not None:
                h.hold_time, h.threshold = s.hold_time, s.threshold
        self.hold.auto_space, self.hold.auto_space_delay = s.auto_space, s.auto_space_delay
        self.matcher.reject_distance = s.max_distance
        if self._cache.get("appearance") != s.appearance:
            self._cache["appearance"] = s.appearance
            ctk.set_appearance_mode(s.appearance)
        s.save(SETTINGS_PATH)

    # ------------------------------------------------------------------ chart
    def open_chart_large(self) -> None:
        if self.chart is None:
            return
        win = ctk.CTkToplevel(self)
        win.title("Alphabet chart")
        win.configure(fg_color=CANVAS)
        size = fit(self.chart.size, (1000, self.winfo_screenheight() - 160))
        win._image = paper_image(self.chart, size)            # keep a reference
        ctk.CTkLabel(win, text="", image=win._image).pack(padx=10, pady=10)
        win.after(100, win.lift)

    # ------------------------------------------------------------------ close
    def _on_close(self) -> None:
        self.stop_camera()
        self.destroy()


def main() -> None:
    App().mainloop()


if __name__ == "__main__":
    main()
