"""Ego3D-Bench (Gholami et al., ICLR 2026; arXiv 2509.06266) — data loader and scorer.

Data layout (``data/Ego3D-Bench/``, HF ``vbdai/Ego3D-Bench``, CC BY 4.0 over the Waymo / Argoverse 2 / nuScenes terms):
    test/data-00000-of-00001.arrow      8,675 rows (Arrow IPC stream written by ``datasets``)
    images/<file>.jpg                   the 1,628 camera images of ``raw_images.zip`` (flat; every file is referenced)
Row fields: idx (int64; a counter that restarts per (source, category) — 733 distinct values over 8,675 rows, so it is NOT an item
id), source (nuscenes 2,231 / waymo 2,861 / argoverse 3,583), category (10 values, below), images (struct with the eight view slots
Back, Back_Left, Back_Right, Front, Front_Left, Front_Right, Side_Left, Side_Right; a view the source does not have holds ""),
question (header "These are five/six/seven camera views mounted on an ego car", one "<View> view: <image>" line per view in the
dataset's order, then the question), options (list of "A.text" / "A. text" strings for the eight MC categories, None for the two
numeric ones), answer (option letter, or metres as decimal text such as "13.7").
Views per source: nuScenes 6 (Front Left, Front, Front Right, Back Right, Back, Back Left); Waymo 5 (Front, Front Left, Side Left,
Front Right, Side Right); Argoverse 7 (Front Left, Front, Front Right, Right, Back Right, Back Left, Left — its "Right" / "Left"
lines are the Side_Right / Side_Left slots, the ring_side_* cameras).
Categories (n): Ego_Centric_Absolute_Distance 687 (numeric) · Ego_Centric_Absolute_Distance_MultiChoice 687 (4 options) ·
Ego_Centric_Relative_Distance 937 (yes/no) · Ego_Centric_Motion_Reasoning 757 (yes/no) · Object_Centric_Absolute_Distance 937
(numeric; 6 items have gold 0.0) · Object_Centric_Absolute_Distance_MultiChoice 937 (4) · Object_Centric_Relative_Distance 714
(2 free-text options, "ego car" vs an object) · Object_Centric_Motion_Reasoning 1,791 (yes/no) · Localization 770 (4: Front / Back /
Right / Left) · Travel_Time 458 (4 time ranges).

Sample ids: the 0-based row position in the arrow file, as a string ("0" .. "8674"); the dataset's ``idx`` is kept in ``idx``.

Prompt (benchmark-agnostic shaping of the INPUT only): the question text verbatim except that each view line's "<image>" becomes
"(image N)", N being the 1-based position of that view in ``images`` (the files are listed in the question's order, so the text still
says which view is which). MC items carry the parsed options in ``choices`` (letter -> text), which both entrypoints append as
"A. text" lines (the options are never written into the question text); numeric items get the sentence
"Answer with a single number in metres." appended and no choices. ``data_specific_prompt`` is empty.

Scoring (declared deviation from the official ``utils/eval.py``, an exact-string match that mis-handles yes/no answers and silently
drops zero predictions). Every prediction is first normalised (full-width punctuation, invisible
characters) and stripped of TeX wrappers — ``\\text{}`` / ``\\textbf{}`` / ``\\mathrm{}`` and friends anywhere, ``$..$`` / ``\\(..\\)``
around the whole snippet, nested ``\\boxed{}`` — so "\\text{C}" (what the CoT entrypoint hands over after stripping the box) and
"\\boxed{\\text{C}}" (the agent's raw final answer) read identically. ``\\boxed{}`` is matched brace-balanced; a trailing
unterminated "\\boxed{X" (the remnant the CoT entrypoint's greedy strip leaves from a two-box reply) counts as the last box.
    MC       letter accuracy. The predicted letter comes from the last ``\\boxed{}`` content when present, else from the text: a bare
             letter, a leading "X." / "(X)" / "X:" label, "answer is X" / "option X" markers (last occurrence), "(X)" / "X." anywhere,
             a trailing capital letter; failing that the text is matched to an option: normalised equality (also after the last
             "answer" marker), "yes" / "no" as the leading word or the final word, a numeric option such as "35 meters" by value
             (the single option value named in the text), a free-text option set's single option text contained in the answer, or —
             single-word option sets such as Front / Back / Right / Left — the option alone or preceded only by "the", "at the",
             "to the", "on the", "in", "in the", "its". A reply that names TWO different option texts / values ("Between 25 and 40
             meters", "yes and no", "back-left", "A or B") is undecided and unparsed, as is a letter outside the item's option set
             or any other text; unparsed scores 0.
    numeric  Mean Relative Accuracy (VSI-Bench rule): mean over the thresholds 0.50, 0.55, ..., 0.95 of 1[|pred - gt| / gt <= 1 - thr].
             pred comes from the final answer: the boxed content when it holds a number, else the text after the last "answer"
             marker, else the whole text. Inside that segment view references ("(image 2)", "view 1", "frame 4", "camera 2",
             "img 5") and percentages ("12%") are deleted, thousands separators dropped ("1,234" -> 1234), an uncertainty keeps its
             central value ("13.7 ± 1.5 m" -> 13.7) and a range becomes its midpoint ("20 to 25 m", "20-25 m", "between 20 and 25
             meters" -> 22.5 — a declared convention, not the official rule). Then the number immediately followed by a length unit
             (m / meter(s) / metre(s) / km / cm / mm / ft / feet / inch(es), converted to metres) is taken when exactly one such number
             exists, else the LAST number (converted when it carries a unit itself). gt == 0 scores 1 iff pred == 0
             (``mean_relative_accuracy``'s exact zero policy). The absolute error is kept for RMSE / MAE in metres over the parsed
             items, plus an RMSE variant with unparsed predictions counted as 0 m and ``rmse_official_style``: the official
             ``utils/eval.py`` rule (FIRST number anywhere in the prediction text, clipped to min(pred, 100), predictions that are
             0 or have no number skipped), reported next to ours so both can be quoted.
    headline overall_mc_macro = unweighted mean of the eight MC category accuracies (the paper's Avg); the two numeric categories are
             reported separately (MRA, RMSE); overall_item_mean = plain mean of all item scores; per-source breakdowns.
Nothing here depends on which arm produced the answer.

Reference: https://github.com/vbdi/Ego3D-Bench · https://huggingface.co/datasets/vbdai/Ego3D-Bench
"""

from __future__ import annotations

import ast
import glob
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from spatial_agent.evals.base import BaseBenchmark, BaseBenchmarkSample
from spatial_agent.evals.scoring import (
    get_prediction,
    mean_relative_accuracy,
    write_json,
    write_results_summary,
)

CATEGORIES = [
    "Ego_Centric_Absolute_Distance",
    "Ego_Centric_Absolute_Distance_MultiChoice",
    "Ego_Centric_Relative_Distance",
    "Ego_Centric_Motion_Reasoning",
    "Object_Centric_Absolute_Distance",
    "Object_Centric_Absolute_Distance_MultiChoice",
    "Object_Centric_Relative_Distance",
    "Object_Centric_Motion_Reasoning",
    "Localization",
    "Travel_Time",
]
NUMERIC_CATEGORIES = ["Ego_Centric_Absolute_Distance", "Object_Centric_Absolute_Distance"]
MC_CATEGORIES = [c for c in CATEGORIES if c not in NUMERIC_CATEGORIES]
SOURCES = ["nuscenes", "waymo", "argoverse"]
VIEW_SLOTS = ["Front", "Front_Left", "Front_Right", "Side_Left", "Side_Right", "Back_Left", "Back", "Back_Right"]
VIEW_ALIASES = {"Right": "Side_Right", "Left": "Side_Left"}  # Argoverse's "Right view" / "Left view" lines
NUMERIC_POST_PROMPT = "Answer with a single number in metres."
IMAGE_DIR = "images"
ARROW_GLOB = os.path.join("test", "data-*.arrow")

_LETTERS = "ABCDEFGH"
_VIEW_LINE_RE = re.compile(r"^(?P<view>[A-Za-z][A-Za-z ]*?) view: <image>(?P<tail>\s*)$")
_OPTION_RE = re.compile(r"^\s*([A-Za-z])\s*[.):]\s*(.*?)\s*$")
_NUM_RE = re.compile(r"(?:\d+\.\d+|\d+|\.\d+)")
# TeX text wrappers (content without braces; applied repeatedly, so nested wrappers unwrap inside-out), math delimiters
# around a whole snippet, and the opening of a \boxed{} (closed by brace counting, so any nesting depth works).
_TEX_WRAP_RE = re.compile(
    r"\\(?:text|textbf|textit|textrm|texttt|textsf|mathrm|mathbf|mathit|mathsf|mathtt|operatorname)\s*\{([^{}]*)\}")
_MATH_DELIM_RE = re.compile(r"\A(?:\$\$(.*?)\$\$|\$([^$]*)\$|\\\((.*?)\\\)|\\\[(.*?)\\\])\Z", re.DOTALL)
_BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")

# Full-width / typographic punctuation and invisible characters -> ASCII.
_PUNCT_NORMALISE = str.maketrans({
    "（": "(", "）": ")", "：": ":", "．": ".", "，": ",", "－": "-",
    "–": "-", "—": "-", "“": '"', "”": '"', "‘": "'", "’": "'",
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00a0": " ",
})

# Explicit answer markers (STRONG) vs. a mere mention of an option (WEAK). The letter after a marker may be "(x)" in any case, a
# capital letter not glued to a word or number, or a lower-case letter only as the final token ("answer is a car" never yields A).
_STRONG_MARKERS = (
    r"final\s+answer|correct\s+answer|best\s+answer|the\s+answer|my\s+answer|answer|"
    r"correct\s+option|best\s+option|correct\s+choice|best\s+choice|"
    r"i\s+(?:would\s+)?(?:choose|select|pick|go\s+with)"
)
_WEAK_MARKERS = r"option|choice"


def _marker_pattern(words: str) -> "re.Pattern[str]":
    return re.compile(
        r"(?i:" + words + r")\b\s*(?i:is|would\s+be|should\s+be|must\s+be)?\s*[:\-=]?\s*"
        r"(?:\(\s*([A-Ha-h])\s*\)"
        r"|([A-H])(?![A-Za-z0-9])"
        r"|([a-h])(?=[\s\.\!\)\,]*$))"
    )


_STRONG_RE = _marker_pattern(_STRONG_MARKERS)
_WEAK_RE = _marker_pattern(_WEAK_MARKERS)
_ANSWER_TAIL_RE = re.compile(r"(?i)(?:final\s+answer|answer|option|choice)\s*(?:is|would\s+be|:|=|-)?\s*")

# ── numeric parsing (shared by extract_number and the numeric-option text match) ─────────────────────────────────────
# View / image references and percentages are deleted before any number is read: "(image 2)", "image 3", "view 1", "frame 4",
# "camera 2", "img 5", "the 2nd image", "12%".
_VIEW_REF_RE = re.compile(r"(?i)\(?\s*\b(?:image|img|picture|photo|view|frame|camera|cam)s?\s*(?:#|no\.?|number)?\s*\d+\s*\)?")
_ORDINAL_VIEW_RE = re.compile(r"(?i)\b\d+(?:st|nd|rd|th)\s+(?:image|img|picture|photo|view|frame|camera|cam)s?\b")
_PERCENT_RE = re.compile(r"(?i)[-+]?(?:\d+(?:\.\d+)?|\.\d+)\s*(?:%|percent\b)")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_FLOAT = r"(?:\d+(?:\.\d+)?|\.\d+)"
_UNIT_ALT = (r"(?:kilomet(?:er|re)s?|centimet(?:er|re)s?|millimet(?:er|re)s?|met(?:er|re)s?|km|cm|mm|m|ft|foot|feet|"
             r"inch(?:es)?|in\.)")
_UNIT_FACTORS = {
    "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
    "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0, "kilometre": 1000.0, "kilometres": 1000.0,
    "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01, "centimetre": 0.01, "centimetres": 0.01,
    "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001, "millimetre": 0.001, "millimetres": 0.001,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
}
_UNIT_NUM_RE = re.compile(r"(?i)(?<![\w.])(" + _FLOAT + r")\s*-?\s*(" + _UNIT_ALT + r")(?![A-Za-z])")
_PM_RE = re.compile(r"(" + _FLOAT + r")\s*(?:±|\+/-|\+-|-/\+)\s*" + _FLOAT)
_BETWEEN_RE = re.compile(r"(?i)\bbetween\s+(" + _FLOAT + r")(\s*" + _UNIT_ALT + r"(?![A-Za-z]))?\s+and\s+(" + _FLOAT + r")(?![\w.]*%)")
_RANGE_RE = re.compile(r"(?i)(?<![\w.])(" + _FLOAT + r")(\s*" + _UNIT_ALT + r"(?![A-Za-z]))?\s*(?:-|\bto\b)\s*(" + _FLOAT + r")(?![\w.]*%)")
_OFFICIAL_NUM_RE = re.compile(r"[-+]?\d*\.?\d+")   # utils/eval.py: extract_number_from_answer_tag_exact_num


# ── parsing helpers ──────────────────────────────────────────────────────


def _as_dict(value: Any) -> Dict[str, Any]:
    """The ``images`` field: a struct (dict) in the arrow file; accept its string repr too."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        text = value.strip()
        if not text or text == "None":
            return {}
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}


def _as_list(value: Any) -> List[str]:
    """The ``options`` field: a list of strings, None, or (defensively) a string repr / "None"."""
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text or text == "None":
            return []
        if text.startswith("["):
            try:
                parsed = ast.literal_eval(text)
                return [str(x) for x in parsed]
            except (ValueError, SyntaxError):
                pass
        return [ln for ln in (t.strip() for t in text.splitlines()) if ln]
    return [str(x) for x in list(value)]


def parse_options(raw: Any) -> Dict[str, str]:
    """["A.35 meters", "B. no", "C.ego car"] -> {"A": "35 meters", "B": "no", "C": "ego car"}."""
    out: Dict[str, str] = {}
    for opt in _as_list(raw):
        m = _OPTION_RE.match(opt)
        if m and m.group(1).upper() in _LETTERS:
            out[m.group(1).upper()] = m.group(2).strip()
        else:
            out[_LETTERS[len(out)]] = opt.strip()
    return out


def render_question(question: str) -> "tuple[str, List[str]]":
    """Replace each "<View> view: <image>" line's placeholder with "(image N)" and return (text, [view names in order])."""
    views: List[str] = []
    lines = question.split("\n")
    for i, line in enumerate(lines):
        m = _VIEW_LINE_RE.match(line)
        if not m:
            continue
        views.append(m.group("view").strip())
        lines[i] = f"{m.group('view')} view: (image {len(views)}){m.group('tail')}"
    text = "\n".join(lines)
    if "<image>" in text:
        raise ValueError(f"Ego3D-Bench: '<image>' placeholder outside a view line: {question[:200]!r}")
    return text, views


def view_slot(view_name: str) -> str:
    """"Front Left" -> "Front_Left"; "Right" / "Left" (Argoverse) -> "Side_Right" / "Side_Left"."""
    name = view_name.strip()
    return VIEW_ALIASES.get(name, name.replace(" ", "_"))


def _boxed_spans(text: str) -> List[Tuple[int, int, str, bool]]:
    """(start, end, content, complete) for every top-level ``\\boxed{...}`` in ``text``, brace-balanced to any depth. An
    unterminated ``\\boxed{`` (the remnant the CoT entrypoint's greedy ``\\boxed{(.+)}`` strip leaves when a reply holds two
    boxes: "A} ..., but on reflection \\boxed{C") is the last span, runs to the end of the text and is flagged complete=False."""
    spans: List[Tuple[int, int, str, bool]] = []
    pos = 0
    while True:
        m = _BOXED_OPEN_RE.search(text, pos)
        if not m:
            return spans
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth:
            spans.append((m.start(), len(text), text[m.end():], False))
            return spans
        spans.append((m.start(), i, text[m.end():i - 1], True))
        pos = i


def _unwrap_tex(s: str, peel_boxed: bool = True) -> str:
    """Remove TeX wrappers until nothing changes: ``\\text{..}`` / ``\\textbf{..}`` / ``\\mathrm{..}`` etc. anywhere
    (innermost first), ``$..$`` / ``\\(..\\)`` / ``\\[..\\]`` around the whole snippet and, with ``peel_boxed``, a
    ``\\boxed{..}`` that IS the whole snippet (nested boxes). "\\text{C}" -> "C"; "\\boxed{\\text{No}}" -> "No";
    "34.28 \\text{ m}" -> "34.28  m"."""
    prev = None
    while s != prev:
        prev = s
        s = _TEX_WRAP_RE.sub(r"\1", s.strip())
        m = _MATH_DELIM_RE.match(s)
        if m:
            s = next(g for g in m.groups() if g is not None)
        if peel_boxed:
            spans = _boxed_spans(s)
            if len(spans) == 1 and spans[0][0] == 0 and spans[0][1] == len(s):
                s = spans[0][2]
    return s.strip()


def _boxed_contents(text: str) -> List[str]:
    """Contents of every top-level ``\\boxed{}`` in order (a trailing unterminated box included), TeX wrappers removed."""
    return [_unwrap_tex(content) for _start, _end, content, _complete in _boxed_spans(text)]


def _prepare(prediction: str) -> str:
    """Punctuation-normalised, TeX-unwrapped text (boxes kept), so "\\text{C}" and "\\boxed{\\text{C}}" read the same."""
    return _unwrap_tex(str(prediction).translate(_PUNCT_NORMALISE), peel_boxed=False)


def _norm_text(s: str) -> str:
    """Normalise free text for option-text comparison: lower-case, no markdown / brackets / trailing punctuation / TeX wrappers,
    thousands separators dropped ("1,000" -> "1000"), "5 to 10" / "5 - 10" -> "5-10" (the option texts' range form),
    "m" -> "meters" and "s" / "sec" / "secs" / "second" -> "seconds" after a number."""
    s = str(s).translate(_PUNCT_NORMALISE).lower()
    s = _unwrap_tex(s)
    s = re.sub(r"[\*`\"'_\\]", " ", s)
    s = s.strip().strip("()[]{}").strip()
    s = re.sub(r"[\.\!\,\;\:]+$", "", s).strip()
    s = re.sub(r"\s+", " ", s).strip()
    s = _THOUSANDS_RE.sub("", s)
    s = re.sub(r"(?<=\d) ?(?:-|to) ?(?=\d)", "-", s)
    s = re.sub(r"(?<=\d) ?(?:m|meter|metre|meters|metres)\b", " meters", s)
    s = re.sub(r"(?<=\d) ?(?:s|sec|secs|second|seconds)\b", " seconds", s)
    s = re.sub(r"\b(?:m|meter|metre|meters|metres)\b", "meters", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_refs(s: str) -> str:
    """Delete view / image references and percentages, so their digits are never read as the answer."""
    s = _VIEW_REF_RE.sub(" ", s)
    s = _ORDINAL_VIEW_RE.sub(" ", s)
    return _PERCENT_RE.sub(" ", s)


def _letter_in(snippet: str, valid: str) -> str:
    """Option letter in a snippet, or "". Explicit letters outside ``valid`` yield "" (an invalid option is not re-interpreted)."""
    s = snippet.strip()
    if not s:
        return ""
    # 1. the whole snippet is one letter: "C", "(C)", "C.", "**C**", "c"
    m = re.fullmatch(r"[\*\s]*\(?\s*([A-Za-z])\s*[\)\.\:\!\,]?[\*\s]*", s)
    if m:
        letter = m.group(1).upper()
        return letter if letter in valid else ""
    t = re.sub(r"[\*_`\"']+", " ", s).strip()
    # 2. a leading label: "B. no", "(c) ego car", "C: ...", "A.ego car" (lower-case only when followed by a space or the end)
    m = re.match(r"\(?\s*([A-Z])\s*[\)\.\:](?=\s|$|[A-Za-z])", t) or re.match(r"\(?\s*([a-z])\s*[\)\.\:](?=\s|$)", t)
    if m:
        letter = m.group(1).upper()
        return letter if letter in valid else ""
    # 3. strong markers ("the answer is X", "Answer: (x)", "I choose X"), last occurrence
    ms = list(_STRONG_RE.finditer(t))
    if ms:
        letter = next(g for g in ms[-1].groups() if g).upper()
        return letter if letter in valid else ""
    # 4. weak markers ("option X", "choice (x)"), last occurrence
    ms = list(_WEAK_RE.finditer(t))
    if ms:
        letter = next(g for g in ms[-1].groups() if g).upper()
        return letter if letter in valid else ""
    # undecided "A or B" / "A/B" (two different valid letters joined only by a connector) -> unparsed
    m = re.search(r"(?<![A-Za-z0-9])([" + valid + r"])\)?\s*(?:or|/|,|and|&|vs\.?|versus)\s*\(?([" + valid + r"])(?![A-Za-z0-9])", t)
    if m and m.group(1) != m.group(2):
        return ""
    # 5. "(X)" anywhere (valid letters only), last
    found = re.findall(r"\(([" + valid + r"])\)", t)
    if found:
        return found[-1]
    # 6. "X." / "X:" / "X)" anywhere, not glued to a word or number, last
    found = re.findall(r"(?<![A-Za-z0-9])([" + valid + r"])[\.\:\)](?![A-Za-z0-9])", t)
    if found:
        return found[-1]
    # 7. a trailing capital letter: "I think it is C"
    m = re.search(r"(?<![A-Za-z0-9])([" + valid + r"])[\.\)\!\,]?\s*$", t)
    if m:
        return m.group(1)
    # 8. exactly one alphabetic character in the whole snippet
    clean = re.sub(r"[^A-Za-z]", "", t)
    if len(clean) == 1 and clean.upper() in valid:
        return clean.upper()
    return ""


_SINGLE_WORD_LEAD = r"(?:the|at the|to the|on the|in|in the|its|at its|to its|on its)"


def _letter_from_text(snippet: str, choices: Dict[str, str]) -> str:
    """Map an answer given as option TEXT (or yes/no, or a numeric option's value) to its letter; "" if no unambiguous match.
    An answer that names two different options ("Between 25 and 40 meters", "yes and no", "back-left") is undecided -> ""."""
    norm_opts = {L: _norm_text(t) for L, t in choices.items() if str(t).strip()}
    if not norm_opts:
        return ""
    cands = [_norm_text(snippet)]
    ms = list(_ANSWER_TAIL_RE.finditer(snippet))
    if ms:
        tail = _norm_text(snippet[ms[-1].end():])
        if tail and tail not in cands:
            cands.append(tail)
    cands = [c for c in cands if c]
    # a. normalised equality
    for c in cands:
        hits = [L for L, t in norm_opts.items() if t == c]
        if len(hits) == 1:
            return hits[0]
    # b. yes / no items: the leading word, else the final word; both words present ("yes and no") -> undecided
    yes_no = {t: L for L, t in norm_opts.items() if t in ("yes", "no")}
    if yes_no:
        for c in cands:
            words = set(re.findall(r"\b(yes|no)\b", c)) & set(yes_no)
            if len(words) >= 2:
                continue
            m = re.match(r"(yes|no)\b", c) or re.search(r"(?<![a-z0-9])(yes|no)$", c)
            if m and m.group(1) in yes_no:
                return yes_no[m.group(1)]
        return ""
    # c. numeric options ("35 meters"): a bare number with an optional unit, else the single option VALUE named in the text
    #    (view references and percentages removed first); two different option values named -> undecided
    opt_values: Dict[str, float] = {}
    for L, t in norm_opts.items():
        m = re.fullmatch(r"((?:\d+\.\d+|\d+))(?: meters| seconds)?", t)
        if m:
            opt_values[L] = float(m.group(1))
    if opt_values and len(opt_values) == len(norm_opts):
        for c in cands:
            m = re.fullmatch(r"(?:about |approximately |around |roughly |~ ?)?((?:\d+\.\d+|\d+))(?: meters| seconds)?", c)
            if m:
                v = float(m.group(1))
                hits = [L for L, x in opt_values.items() if x == v]
                if len(hits) == 1:
                    return hits[0]
        for c in cands:
            named = {float(x) for x in _NUM_RE.findall(_strip_refs(c))}
            hits = [L for L, v in opt_values.items() if v in named]
            if len(hits) == 1:
                return hits[0]
        return ""
    # d. free-text options: the option texts contained in the candidate, word-bounded. Two or more -> undecided; exactly one ->
    #    that option, except that single-word option sets (Front / Back / Right / Left) accept only the option alone or preceded
    #    by "the" / "at the" / "to the" / "on the" / "in" / "in the" / "its" ("back-left", "upper left" stay unparsed).
    single_word = all(" " not in t and "-" not in t for t in norm_opts.values())
    for c in cands:
        named = [L for L, t in norm_opts.items() if re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", c)]
        if len(named) != 1:
            continue
        L, t = named[0], norm_opts[named[0]]
        if not single_word or re.fullmatch(r"(?:.*\b" + _SINGLE_WORD_LEAD + r" )?" + re.escape(t), c):
            return L
    return ""


def extract_letter(prediction: str, choices: Optional[Dict[str, str]] = None) -> str:
    """Predicted option letter for an MC item, restricted to the item's letters; "" when unparsable."""
    if prediction is None:
        return ""
    choices = choices or {}
    valid = "".join(L for L in _LETTERS if L in {str(k).upper() for k in choices}) or "ABCD"
    text = _prepare(prediction)
    if not text:
        return ""
    boxed = _boxed_contents(text)
    snippet = boxed[-1] if boxed else text  # a declared final answer is the only thing that is read
    letter = _letter_in(snippet, valid)
    if letter:
        return letter
    return _letter_from_text(snippet, choices)


def _midpoint(m: "re.Match[str]") -> str:
    """Range -> its midpoint (a declared convention), keeping a unit written after the first number: "20 m to 25 m" -> "22.5 m m"."""
    mid = (float(m.group(1)) + float(m.group(3))) / 2.0
    return ("%.6f" % mid).rstrip("0").rstrip(".") + (m.group(2) or "")


def _to_metres(num: str, unit: str) -> float:
    return float(num) * _UNIT_FACTORS[unit.lower().rstrip(".")]


def _number_in(seg: str) -> Optional[float]:
    """The answer number in a segment of final-answer text (see the module docstring, "numeric")."""
    seg = _THOUSANDS_RE.sub("", _strip_refs(seg))
    seg = _PM_RE.sub(r"\1", seg)                       # "13.7 ± 1.5" -> "13.7"
    seg = _BETWEEN_RE.sub(_midpoint, seg)              # "between 20 and 25" -> "22.5"
    seg = _RANGE_RE.sub(_midpoint, seg)                # "20 to 25" / "20-25" -> "22.5"
    units = list(_UNIT_NUM_RE.finditer(seg))
    if len(units) == 1:
        return _to_metres(units[0].group(1), units[0].group(2))
    nums = list(_NUM_RE.finditer(seg))
    if not nums:
        return None
    last = nums[-1]
    for u in units:
        if u.start(1) == last.start():
            return _to_metres(u.group(1), u.group(2))
    try:
        return float(last.group())
    except ValueError:
        return None


def extract_number(prediction: str) -> Optional[float]:
    """The number in the final answer: the boxed content when it holds a number, else the text after the last "answer" marker,
    else the whole text — view references / percentages deleted, thousands separators dropped, "±" reduced to its central value,
    ranges replaced by their midpoint, then the single unit-bearing number (converted to metres) or the LAST number."""
    if prediction is None:
        return None
    text = _prepare(prediction)
    if not text:
        return None
    boxed = _boxed_contents(text)
    seg = None
    if boxed and _NUM_RE.search(_strip_refs(boxed[-1])):
        seg = boxed[-1]
    if seg is None:
        seg = text
        ms = list(re.finditer(r"(?i)(?:final\s+answer|answer)\s*(?:is|:|=|would\s+be)?", seg))
        if ms:
            tail = seg[ms[-1].end():]
            if _NUM_RE.search(_strip_refs(tail)):
                seg = tail
    return _number_in(seg)


def official_first_number(prediction: str) -> Optional[float]:
    """The official ``utils/eval.py`` reading: the FIRST number anywhere in the raw prediction text (``[-+]?\\d*\\.?\\d+``), None
    when there is none. Its RMSE loop skips predictions that are None or 0 and clips the rest to min(pred, 100)."""
    if prediction is None:
        return None
    m = _OFFICIAL_NUM_RE.search(str(prediction))
    if not m:
        return None
    try:
        return float(m.group())
    except ValueError:
        return None


# ── sample / benchmark ───────────────────────────────────────────────────


@dataclass
class Ego3DBenchSample(BaseBenchmarkSample):
    """One Ego3D-Bench item. ``choices`` (letter -> text) is appended by the entrypoints; empty for numeric items."""

    choices: Dict[str, str] = field(default_factory=dict)
    category: str = ""           # == question_type
    source: str = ""             # nuscenes | waymo | argoverse
    is_numeric: bool = False
    idx: int = -1                # the dataset's per-(source, category) counter (not unique)
    row: int = -1                # 0-based row position in the arrow file (== int(sample_id))
    front_image: str = ""        # file name of the Front view (scene key)
    views: List[str] = field(default_factory=list)        # view names in display order, e.g. ["Front Left", "Front", ...]
    image_names: List[str] = field(default_factory=list)  # file names in display order
    n_options: int = 0


class Ego3DBench(BaseBenchmark):
    """Ego3D-Bench loader and scorer (MC accuracy with an 8-category macro; numeric MRA + RMSE)."""

    data_specific_prompt = ""  # numeric items carry their own format sentence; MC items carry lettered options

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None, require_images: bool = True):
        self.require_images = require_images
        self._image_dir = os.path.join(os.path.abspath(data_path), IMAGE_DIR)
        self.missing_images: List[str] = []
        super().__init__(data_path, question_type)

    # ── loading ──────────────────────────────────────────────────────────

    def _wants(self, category: str, source: str, is_numeric: bool) -> bool:
        """question_type filter: a category name, a source, or "mc" / "numeric" (case-insensitive)."""
        if not self.question_type_filter:
            return True
        wanted = {str(q).strip().lower() for q in self.question_type_filter}
        keys = {category.lower(), source.lower(), "numeric" if is_numeric else "mc"}
        return bool(keys & wanted)

    @staticmethod
    def _read_rows(data_path: str) -> List[Dict[str, Any]]:
        import pyarrow as pa
        import pyarrow.ipc as ipc

        files = sorted(glob.glob(os.path.join(data_path, ARROW_GLOB)))
        if not files:
            raise FileNotFoundError(
                f"Ego3D-Bench arrow file not found under {data_path}/test/ (HF vbdai/Ego3D-Bench: test/data-00000-of-00001.arrow)")
        rows: List[Dict[str, Any]] = []
        for f in files:
            with pa.memory_map(f) as src:
                try:
                    table = ipc.open_stream(src).read_all()
                except pa.ArrowInvalid:
                    table = ipc.open_file(src).read_all()
            rows.extend(table.to_pylist())
        return rows

    def read_data(self) -> None:
        self.data_path = os.path.abspath(self.data_path)
        rows = self._read_rows(self.data_path)
        seen_files: Dict[str, bool] = {}
        for row_pos, row in enumerate(rows):
            category = str(row.get("category") or "").strip()
            source = str(row.get("source") or "").strip()
            if category not in CATEGORIES:
                raise ValueError(f"Ego3D-Bench: unknown category {category!r} at row {row_pos}")
            is_numeric = category in NUMERIC_CATEGORIES
            if not self._wants(category, source, is_numeric):
                continue
            slots = _as_dict(row.get("images"))
            question_raw = str(row.get("question") or "")
            text, views = render_question(question_raw)
            if not views:
                raise ValueError(f"Ego3D-Bench: no '<View> view: <image>' lines at row {row_pos}")
            names: List[str] = []
            for v in views:
                slot = view_slot(v)
                name = str(slots.get(slot) or "").strip()
                if not name:
                    raise ValueError(f"Ego3D-Bench: view {v!r} (slot {slot}) has no image at row {row_pos} (slots: {slots})")
                names.append(name)
            images = [os.path.join(self._image_dir, n) for n in names]
            for n, p in zip(names, images):
                if n not in seen_files:
                    seen_files[n] = os.path.isfile(p)
                if not seen_files[n] and n not in self.missing_images:
                    self.missing_images.append(n)
            choices = {} if is_numeric else parse_options(row.get("options"))
            answer = str(row.get("answer") or "").strip()
            if is_numeric:
                float(answer)  # must be a number
                text = f"{text}\n{NUMERIC_POST_PROMPT}"
            else:
                answer = answer.upper()
                if not choices or answer not in choices:
                    raise ValueError(f"Ego3D-Bench: answer {answer!r} not among options {choices} at row {row_pos}")
            idx_val = row.get("idx")
            self.data.append(Ego3DBenchSample(
                sample_id=str(row_pos),
                question=text,
                question_type=category,
                images=images,
                answer=answer,
                choices=choices,
                category=category,
                source=source,
                is_numeric=is_numeric,
                idx=int(idx_val) if idx_val is not None else -1,
                row=row_pos,
                front_image=str(slots.get("Front") or "").strip(),
                views=views,
                image_names=names,
                n_options=len(choices),
            ))
        if self.missing_images:
            msg = (f"Ego3D-Bench: {len(self.missing_images)} referenced image files are missing under {self._image_dir} "
                   f"(e.g. {self.missing_images[:3]}); unzip raw_images.zip into it")
            if self.require_images:
                raise FileNotFoundError(msg)
            print(f"[Ego3DBench][Warning] {msg}")
        print(f"[Ego3DBench] Loaded {len(self.data)} items from {self.data_path} "
              f"({len(seen_files)} distinct image files referenced)")

    # ── scoring ──────────────────────────────────────────────────────────

    def extract_answer(self, prediction: str) -> str:
        """Generic: the last boxed content if present, else the stripped text (per-item parsing happens in score_item)."""
        if not prediction:
            return ""
        boxed = _boxed_contents(str(prediction))
        return (boxed[-1] if boxed else str(prediction)).strip()

    def score_item(self, s: Ego3DBenchSample, prediction: str) -> Dict[str, Any]:
        raw = "" if prediction is None else str(prediction)
        if s.is_numeric:
            gt = float(s.answer)
            val = extract_number(raw)
            if val is None:
                return {"score": 0.0, "parsed": "", "unparsed": True, "abs_error": None, "kind": "numeric", "zero_gold": gt == 0}
            score = float(mean_relative_accuracy(val, gt))
            return {"score": score, "parsed": val, "unparsed": False, "abs_error": abs(val - gt), "kind": "numeric",
                    "zero_gold": gt == 0}
        letter = extract_letter(raw, s.choices)
        gold = str(s.answer).strip().upper()
        return {"score": 1.0 if letter and letter == gold else 0.0, "parsed": letter, "unparsed": not letter,
                "abs_error": None, "kind": "mc", "zero_gold": False}

    def evaluate_single(self, sample: BaseBenchmarkSample, prediction: str) -> Optional[float]:
        return self.score_item(sample, prediction)["score"]

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        detailed: List[Dict[str, Any]] = []
        missing = 0
        for s in self.data:
            pred = get_prediction(predictions, s.sample_id)
            if pred is None or str(pred) == "":
                missing += 1
            r = self.score_item(s, "" if pred is None else str(pred))
            detailed.append({
                "sample_id": s.sample_id, "category": s.category, "source": s.source, "is_numeric": s.is_numeric,
                "n_options": s.n_options, "front_image": s.front_image,   # scene key, for a scene-clustered sensitivity CI
                "gold": s.answer, "prediction": "" if pred is None else str(pred),
                "parsed": r["parsed"], "unparsed": r["unparsed"], "score": r["score"], "correct": r["score"],
                "abs_error": r["abs_error"], "zero_gold": r["zero_gold"],
            })

        def _mean(xs: List[float]) -> Optional[float]:
            return float(sum(xs) / len(xs)) if xs else None

        per_category: Dict[str, float] = {}
        per_category_n: Dict[str, int] = {}
        per_category_unparsed: Dict[str, int] = {}
        per_category_metric: Dict[str, str] = {}
        per_category_rmse: Dict[str, Dict[str, Any]] = {}
        for cat in CATEGORIES:
            items = [d for d in detailed if d["category"] == cat]
            if not items:
                continue
            per_category[cat] = _mean([d["score"] for d in items])
            per_category_n[cat] = len(items)
            per_category_unparsed[cat] = sum(1 for d in items if d["unparsed"])
            per_category_metric[cat] = "mra" if cat in NUMERIC_CATEGORIES else "accuracy"
            if cat in NUMERIC_CATEGORIES:
                errs = [d["abs_error"] for d in items if d["abs_error"] is not None]
                errs_zero = errs + [abs(float(d["gold"])) for d in items if d["abs_error"] is None]
                # official utils/eval.py style: FIRST number in the prediction, skip None / 0, clip to min(pred, 100)
                sq_official = []
                for d in items:
                    v = official_first_number(d["prediction"])
                    if v:
                        sq_official.append((min(v, 100.0) - float(d["gold"])) ** 2)
                per_category_rmse[cat] = {
                    "rmse": math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else None,
                    "mae": _mean(errs),
                    "n_parsed": len(errs),
                    "n_unparsed": len(items) - len(errs),
                    "rmse_unparsed_as_zero": math.sqrt(sum(e * e for e in errs_zero) / len(errs_zero)) if errs_zero else None,
                    "n_zero_gold": sum(1 for d in items if d["zero_gold"]),
                    "rmse_official_style": math.sqrt(sum(sq_official) / len(sq_official)) if sq_official else None,
                    "n_official_style": len(sq_official),
                }
        mc_scores = [per_category[c] for c in MC_CATEGORIES if c in per_category]
        num_scores = [per_category[c] for c in NUMERIC_CATEGORIES if c in per_category]
        mc_items = [d for d in detailed if not d["is_numeric"]]
        num_items = [d for d in detailed if d["is_numeric"]]

        per_source: Dict[str, Dict[str, Any]] = {}
        for src in SOURCES + sorted({d["source"] for d in detailed} - set(SOURCES)):
            items = [d for d in detailed if d["source"] == src]
            if not items:
                continue
            per_source[src] = {
                "item_mean": _mean([d["score"] for d in items]),
                "mc_accuracy": _mean([d["score"] for d in items if not d["is_numeric"]]),
                "numeric_mra": _mean([d["score"] for d in items if d["is_numeric"]]),
                "n": len(items),
                "n_mc": sum(1 for d in items if not d["is_numeric"]),
                "n_numeric": sum(1 for d in items if d["is_numeric"]),
            }

        results: Dict[str, Any] = {
            "overall_mc_macro": _mean(mc_scores),            # unweighted mean over the MC categories present (paper's Avg when all 8)
            "overall_numeric_macro": _mean(num_scores),      # unweighted mean of the two numeric categories' MRA
            "overall_item_mean": _mean([d["score"] for d in detailed]),
            "overall_accuracy": _mean([d["score"] for d in detailed]),   # alias for generic tooling
            "mc_accuracy_micro": _mean([d["score"] for d in mc_items]),
            "numeric_mra_micro": _mean([d["score"] for d in num_items]),
            "n_mc_categories_present": len(mc_scores),
            "per_category": per_category,
            "per_category_metric": per_category_metric,
            "per_category_n": per_category_n,
            "per_category_unparsed": per_category_unparsed,
            "per_category_rmse": per_category_rmse,
            "per_source": per_source,
            "n_items": len(detailed),
            "total_samples": len(detailed),
            "n_mc": len(mc_items),
            "n_numeric": len(num_items),
            "missing_predictions": missing,
            "unparsed_predictions": sum(1 for d in detailed if d["unparsed"]),
            "unparsed_mc": sum(1 for d in mc_items if d["unparsed"]),
            "unparsed_numeric": sum(1 for d in num_items if d["unparsed"]),
            "n_zero_gold": sum(1 for d in detailed if d["zero_gold"]),
            "chance_mc_micro": _mean([1.0 / d["n_options"] for d in mc_items if d["n_options"]]),
            "aggregation": ("overall_mc_macro = unweighted mean of the MC category accuracies (official Avg); numeric categories: "
                            "MRA (item score) and RMSE/MAE in metres over parsed items (rmse_official_style = utils/eval.py rule: "
                            "first number, min(pred, 100), zero / unparsed skipped); overall_item_mean = mean of all item scores"),
            "detailed_results": detailed,
        }
        if output_dir:
            write_results_summary(output_dir, results)
            write_json(os.path.join(output_dir, "results_details.json"), detailed)
        self.pretty_print_results(results)
        return results

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        def _pct(v: Optional[float]) -> str:
            return "  n/a " if v is None else f"{100 * v:5.1f}"

        print(f"\n{'=' * 78}")
        print("Ego3D-Bench results")
        print(f"{'=' * 78}")
        print(f"MC macro (8-cat Avg): {_pct(results.get('overall_mc_macro'))}  [{results.get('n_mc_categories_present')} MC categories] | "
              f"MC micro: {_pct(results.get('mc_accuracy_micro'))} (n={results.get('n_mc')}, chance {_pct(results.get('chance_mc_micro'))}) | "
              f"numeric MRA macro: {_pct(results.get('overall_numeric_macro'))} (n={results.get('n_numeric')}) | "
              f"item mean: {_pct(results.get('overall_item_mean'))} (n={results.get('n_items')})")
        print(f"unparsed: {results.get('unparsed_predictions')} (mc {results.get('unparsed_mc')}, numeric {results.get('unparsed_numeric')}) | "
              f"missing: {results.get('missing_predictions')} | zero-gold items: {results.get('n_zero_gold')}")
        print(f"\n{'Category':<46s} {'metric':>8s} {'score':>6s} {'n':>5s} {'unpar':>5s} {'RMSE m':>8s} {'MAE m':>7s} {'RMSE off.':>9s}")
        print(f"{'-' * 46} {'-' * 8} {'-' * 6} {'-' * 5} {'-' * 5} {'-' * 8} {'-' * 7} {'-' * 9}")
        for cat, v in results.get("per_category", {}).items():
            rm = results.get("per_category_rmse", {}).get(cat, {})
            rmse = rm.get("rmse")
            mae = rm.get("mae")
            off = rm.get("rmse_official_style")
            print(f"{cat:<46s} {results['per_category_metric'][cat]:>8s} {_pct(v):>6s} {results['per_category_n'][cat]:>5d} "
                  f"{results['per_category_unparsed'][cat]:>5d} {('' if rmse is None else f'{rmse:8.2f}'):>8s} "
                  f"{('' if mae is None else f'{mae:7.2f}'):>7s} {('' if off is None else f'{off:9.2f}'):>9s}")
        ps = results.get("per_source", {})
        if ps:
            print(f"\n{'Source':<12s} {'item':>6s} {'MC acc':>7s} {'num MRA':>8s} {'n':>5s}")
            for src, v in ps.items():
                print(f"{src:<12s} {_pct(v['item_mean']):>6s} {_pct(v['mc_accuracy']):>7s} {_pct(v['numeric_mra']):>8s} {v['n']:>5d}")
        print(f"{'=' * 78}\n")
