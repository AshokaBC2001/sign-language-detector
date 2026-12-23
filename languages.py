"""What differs between the sign languages: files, chart, and which hands each letter uses.

Everything else (tracking, features, matching, smoothing) is shared. Examples are
kept apart, so a BSL letter is never compared with an ASL one.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Tuple

from utils import ASSETS_DIR, DATA_DIR, LETTERS


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    chart_path: Path
    chart_box: Tuple[float, float, float, float]    # left, top, right, bottom of the 7 x 4 letter grid
    external_templates: Path                        # from a public dataset
    user_templates: Path                            # your own recordings
    importer: str                                   # script that makes external_templates
    single_hand: bool                               # every letter uses one hand, left or right
    temperature: float                              # see TemplateMatcher
    one_handed: FrozenSet[str] = frozenset()        # exceptions in a two-handed alphabet
    moving: FrozenSet[str] = frozenset()            # drawn with a movement arrow on the chart
    unsupported: FrozenSet[str] = frozenset()       # cannot be told apart from another letter without movement

    def hands_for(self, letter: str) -> int:
        return 1 if self.single_hand or letter in self.one_handed else 2

    @property
    def letters(self) -> List[str]:
        """Letters that can be recorded and detected."""
        return [c for c in LETTERS if c not in self.unsupported]


BSL = Language(
    code="bsl", name="British Sign Language",
    chart_path=ASSETS_DIR / "alphabet_chart.png",
    chart_box=(0.048, 0.190, 0.951, 0.951),         # fits the british-sign.co.uk chart, 3535 x 2500
    external_templates=DATA_DIR / "templates_external.npz",
    user_templates=DATA_DIR / "templates_user.npz",
    importer="import_dataset.py",
    single_hand=False, temperature=0.12, one_handed=frozenset("C"), moving=frozenset("HJ"),
)

# In a single frame J looks like I, and Z looks like D.
# The temperature was chosen on people whose own examples were left out (see evaluate.py).
ASL = Language(
    code="asl", name="American Sign Language",
    chart_path=ASSETS_DIR / "asl_alphabet_chart.png",
    chart_box=(0.0, 0.0, 1.0, 1.0),
    external_templates=DATA_DIR / "templates_external_asl.npz",
    user_templates=DATA_DIR / "templates_user_asl.npz",
    importer="import_asl.py",
    single_hand=True, temperature=0.09, moving=frozenset("JZ"), unsupported=frozenset("JZ"),
)

LANGUAGES: Dict[str, Language] = {language.code: language for language in (BSL, ASL)}
