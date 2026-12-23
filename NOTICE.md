# Notice about third-party data

This project does not contain or redistribute any trained model.

For the reference templates it can read a public hand-landmark dataset:

- Dataset: "BSL Numbers and Alphabet Hand Position for MediaPipe" on Kaggle, by erentatepe.
- It comes from the GitHub project `bsl_numbers_and_alphabet_recognition` by datMaul, a final-year
  project at Brunel University.
- The Kaggle license is listed as "Unknown" and the GitHub repository has no license file.

Because of this:

1. The two CSV files are used for local study only. They are kept in `data/external/` and
   `.gitignore` excludes that folder and the generated `data/templates_external.npz`.
   Do not commit or publish them.
2. No code from that repository was copied. Only the CSV landmark data is read, and the feature
   preparation, matcher, calibration tool and interface in this project were written from scratch.
3. The pickled `.pkl` models in that dataset are deliberately not loaded. Unpickling files from the
   internet can run arbitrary code, and loading a trained model would also go against the
   "no model training" rule of this project.
4. If you publish your work, cite the dataset and its authors, and contact them about permission.
   A safer option is to publish only the code and ask readers to download the data themselves.

The alphabet chart in `assets/alphabet_chart.png` is the "British Sign Language Fingerspelling Chart" from
british-sign.co.uk (marked "Free to print", copyright british-sign.co.uk, all rights reserved). It is not part of
the repository: `.gitignore` excludes it, and each user downloads it themselves. The app assumes a 7 x 4 grid; the
position is set by `chart_box` in `languages.py`.

## American Sign Language

- Dataset: "ASL Now! Fingerspelling" by sid220, https://huggingface.co/datasets/sid220/asl-now-fingerspelling.
  Its page says it is licensed under the MIT License. The dataset holds no separate license file or copyright line, so
  name the author and link the page if you share `data/templates_external_asl.npz`, which is made from it.
- Dataset: "ASL-HG: American Sign Language Hand Gesture Image Dataset", version 1 (2025), by Md. Famidul Islam Pranto,
  Md. Rifatul Islam, Md. Ali Akbor, Nabonita Ghosh, Md. Rahatun Alam, Sudipto Chaki and Md Masudul Islam. Mendeley Data,
  https://doi.org/10.17632/j4y5w2c8w9.1, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
  Changes: hand points were taken from a selection of the photos (20 per letter and person, without J, Z and the numbers)
  and stored in `data/templates_external_asl.npz`. The photos themselves are not included. Keep this credit if you share
  that file.
- Chart: `assets/asl_alphabet_chart_public_domain.png` was put together for this project from the 26 drawings "Sign
  language A.svg" to "Sign language Z.svg" on Wikimedia Commons. They come from wpclipart.com and are marked public
  domain. The colours, the closed wrists and the red arrows were added for this project.
- The app shows the file `assets/asl_alphabet_chart.png`. It is not part of the repository, because a local copy may be
  a chart with other terms (for example the anysign chart, which has no license). Copy the public domain chart to that
  name, as the README describes.
