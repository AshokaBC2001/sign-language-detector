# Sign Language Detector (British and American fingerspelling)

A desktop app that reads the manual alphabet from your webcam and writes the letters into a
text box. Everything runs on your own computer. There is **no model training**: the app compares what
the camera sees with stored example hand shapes (template matching).

Two alphabets are supported. Switch between them with **BSL / ASL** in the sidebar:

- **BSL**, British Sign Language: two-handed (C is one-handed). Chart: `assets/alphabet_chart.png`.
- **ASL**, American Sign Language: one-handed, with either hand. Chart: `assets/asl_alphabet_chart.png`. J and Z are
  not supported yet, because they are moving signs.

Each language has its own examples, so letters of one are never compared with the other.

## How it works

```
webcam -> MediaPipe Hands (21 points per hand) -> 132 numbers -> compare with stored templates
       -> smoothing -> hold the sign for about 1 second -> letter is added to the text
```

1. **MediaPipe** finds up to two hands and gives 21 landmarks for each.
2. The landmarks are turned into a 132-value feature vector. Each hand is moved to its own wrist and
   scaled by its own size, so the position and the distance from the camera do not matter. The relative
   position of the two hands is added as extra values, because many letters depend on it.
3. The **template matcher** measures the distance to every stored example. For each letter it averages
   the 3 closest examples, then turns the distances into probabilities. The best letter and its
   confidence are shown, together with the Top 3.
4. A **vote over the last 7 frames** removes flicker. A letter is only added when it is held above the
   confidence threshold for the hold time (default 1.0 s).

Where the templates come from:

- **Imported templates** from public landmark datasets (see `NOTICE.md`). The BSL one has 23 letters; **H, J and Y are
  missing**. The ASL one has all 24 still letters.
- **Your own templates**, recorded with the guided calibration tool. These are preferred when both match.

Nothing is fitted to the data. If you add or remove templates, the next prediction changes immediately.

## Setup

You need Python 3.9 to 3.12 and a webcam.

```
git clone https://github.com/AshokaBC2001/sign-language-detector.git
cd sign-language-detector
```

**Windows (PowerShell)**

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS or Linux**

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Linux you may also need Tk: `sudo apt install python3-tk`.

## First run

**ASL** works straight away. Give the free chart the name the app looks for, start the app and choose **ASL** in the
sidebar:

```
cp assets/asl_alphabet_chart_public_domain.png assets/asl_alphabet_chart.png
python app.py
```

(On Windows PowerShell `cp` works too.)

**BSL** needs two things that are not in this repository, because their licenses do not clearly allow sharing them:

1. **Examples.** Download `two_hand_dataset.csv` and `one_hand_dataset.csv` from the Kaggle page named in `NOTICE.md`,
   put them in `data/external/` and run `python import_dataset.py`. Or skip the dataset and record all letters yourself.
   The dataset has no H, J and Y, so record those in any case: use **Record** on the Alphabet page, or
   `python calibrate.py --letters H J Y`.
2. **A chart (optional).** Download the right-handed landscape chart from
   https://www.british-sign.co.uk/bsl-fingerspelling-alphabet-chart and save it as `assets/alphabet_chart.png`. The app
   cuts the letters out of a 7 x 4 grid; its position is `chart_box` in `languages.py`. Without a chart the app works, but
   shows no pictures.

`python evaluate.py` writes an accuracy report to `reports/` (optional).

### Rebuilding the ASL templates

The ASL templates (`data/templates_external_asl.npz`) are included, so you only need this to change them:

```
git clone https://huggingface.co/datasets/sid220/asl-now-fingerspelling data/external/asl-now
python import_asl.py
```

Before the second command, download ASL-HG in your browser (link in `NOTICE.md`), take `ASL_Raw_Images.zip` out of the
download and put it in `data/external/`. The importer runs the hand tracker on 20 photos per letter and person.

`calibrate.py` and `evaluate.py` use BSL unless you add `--language asl`.

### Calibration tool

A window shows your camera and the reference chart with the current letter highlighted.

| Key | Action |
|-----|--------|
| SPACE | start recording the current letter (3 second countdown, about 40 samples) |
| N / P | next / previous letter |
| Q or ESC | quit (samples are saved after every letter) |

Useful options: `--letters A B C`, `--samples 60`, `--camera 1`, `--append`. With no options it records all
26 letters. Recording all letters yourself gives the best accuracy for you, because the templates then
match your hands and your camera.

Recordings keep the raw hand points as well as the features, so if `build_features()` changes later, your
recordings are converted when they are loaded and you do not have to record again.

### Using the app

The sidebar has four pages. The camera menu, **Start / Stop** and **Pause / Resume** are at the bottom of it.

- **Detect**: the camera, the detected letter with its hold bar, confidence and closest letters, and your text.
  Buttons: **Erase** (last character), **Space**, **Clear** (asks first when the text is long), **Copy**.
  Keyboard: `BackSpace` erases, `Space` adds a space, `Esc` clears.
- **Practise**: the app shows a letter and its picture (you can hide the picture), you sign it, and it keeps a
  score and a streak. Your score is kept when you visit another page.
- **Alphabet**: all 26 signs. Click one to see it larger and how many examples it has. **Record** adds your own
  examples: after a 3 second countdown it saves 40 samples, and the letter works straight away. Letters marked
  "No examples" cannot be detected until you record them. Recording a letter again replaces your earlier examples
  of it. Only frames that show the right number of hands are used (one for C, two for the others).
- **Settings**: hold time, confidence, match distance, smoothing, auto-space, hand points, mirror view, and light
  or dark appearance, with a live preview. Changes are saved in `settings.json`.

Letters are only added to your text on the Detect page. `Ctrl` (`Cmd` on a Mac) with `1` to `4` switches page.

Double letters (for example the two L in HELLO): sign the first L, relax or lower your hands for a
moment (about 0.6 s), then sign it again. The same letter is not added twice while you keep holding it.

## Tests

```
python -m pytest tests -q
```

On a server without a screen, run the window tests under a virtual display:
`xvfb-run -a python -m pytest tests -q`. The tests use a fake camera, so no webcam is needed. Tests that need a chart or
the BSL templates are skipped when those files are missing.

## Troubleshooting

| Problem | What to try |
|---------|-------------|
| "Cannot open camera" | Close Zoom, Teams or the browser, or choose another camera in the menu. |
| "No templates found" banner | Run `python import_dataset.py`, or record letters with `calibrate.py`. |
| Wrong letters | Record your own samples (`calibrate.py`), raise the threshold, or move so both hands are fully visible. |
| Slow video | Close other apps, or lower the camera resolution in good light. |
| Left-handed signing | Run `python import_dataset.py --mirror` to add mirrored copies. |
| `pip install` fails on mediapipe | Check `python --version`. Use 3.9 to 3.12. |

## Limitations (please read)

- The dataset's 99.8% accuracy in `evaluate.py` comes from a random split of near-identical frames, so it
  is **optimistic**. A fair test is imported templates against your own recordings. After you run
  `calibrate.py`, `evaluate.py` prints that second result.
- The dataset probably comes from one signer and one camera. Other hands, lighting and cameras give lower
  accuracy until you add your own templates.
- The image shape of the dataset is not known. The importer assumes 16:9 (`--aspect`). If imported letters
  match badly but your own samples work well, try `--aspect 1.333`.
- Letters with very similar shapes (for example T and N, or I and E) can be confused.
- MediaPipe sometimes loses a hand when the hands overlap, which blocks some letters for a moment.
- H and J are moving signs. The app compares single frames, so they may be less reliable than the others.
- ASL: look at the "New people" result of `python evaluate.py --language asl`, where each person is tested without
  their own examples: 92% of the photos get the right letter. At 80% confidence the app shows a letter for 76% of them,
  and 98.6% of those are right. These are clear photos of 10 people, so expect less from a moving webcam picture. U (mixed
  up with R), N, M and T are the hardest.
- Only the 26 letters of the chart are supported (no numbers, no words or sentences).

## Project files

| File | Purpose |
|------|---------|
| `app.py` | the CustomTkinter window and the camera thread |
| `logic.py` | settings, smoothing, hold-to-add and practice logic (no GUI code) |
| `matcher.py` | template matcher (distance, voting, probabilities) |
| `utils.py` | hand tracking, feature vector, camera helpers, chart cells |
| `languages.py` | what differs between BSL and ASL: files, chart, hands per letter |
| `import_dataset.py` | converts the public BSL CSV files into templates |
| `import_asl.py` | converts the public ASL samples into templates |
| `calibrate.py` | guided recording of your own templates |
| `evaluate.py` | accuracy report, confusion matrix and ablations |
| `tests/` | automated tests |

## Credits

Landmark data: erentatepe, "BSL Numbers and Alphabet Hand Position for MediaPipe" (Kaggle), from the
Brunel University final-year project by datMaul. See `NOTICE.md` for the license situation.
ASL data: "ASL Now! Fingerspelling" by sid220 (Hugging Face, MIT License) and "ASL-HG" by Pranto et al. (Mendeley Data,
CC BY 4.0). ASL drawings: wpclipart.com, public domain, from
Wikimedia Commons.
Hand tracking: Google MediaPipe. Interface: CustomTkinter.

## License

The code is under the MIT License (see `LICENSE`). The data and pictures from others keep their own terms, which are
listed in `NOTICE.md`.
