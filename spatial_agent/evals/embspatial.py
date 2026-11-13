"""EmbSpatial-Bench (Du et al., ACL 2024; arXiv 2406.05756) -- data loader and letter-accuracy scorer.

EmbSpatial-Bench evaluates embodied spatial understanding from an egocentric view: 3,640 single-image, four-option
multiple-choice questions over six spatial relations, derived from three embodied-scene sources.

    relation   close 612 / far 594 / left 616 / right 620 / above 596 / under 602
    subtask    distance = close + far (1,206; "which listed object is nearest / farthest from you?")
               direction = left + right + above + under (2,434; "how are X and Y positioned?" with four sentence options)
    source     mp3d 1,201 (640x480) / ai2thor 1,239 (300x300) / scannet 1,200 (1296x968, 45 at 640x480)

Data layout (``data/EmbSpatial-Bench/``, HF ``Phineas476/EmbSpatial-Bench``, CC BY 4.0):
    embspatial_bench.json          JSON list of 3,640 items: question_id ("mp3d_0"), data_source, scene_id, question,
                                   relation, answer_options (4 strings), answer (index 0-3), image (base64 JPEG),
                                   objects (names + bboxes of the candidate objects -- metadata, NEVER shown to the model)
    images/<question_id>.jpg       the embedded JPEG bytes, written once on first load (atomic tmp + rename)

Sample: sample_id = question_id; question = the question text verbatim; ``choices`` = the four option texts in dataset
order (the entrypoints append them as "A. .." .. "D. .."); answer = the gold letter chr(65 + index); question_type =
relation; extra fields data_source, scene_id, subtask, answer_index. ``data_specific_prompt`` is the FlagEvalMM
instruction "Answer with the option's letter from the given choices directly." (the authors released no evaluation
code; FlagEvalMM's letter rule is the de-facto official scorer).

Scoring (``evaluate_single`` / ``evaluate``): letter accuracy. The text is first normalised (NFKC, so full-width and
enclosed letters / punctuation become ASCII, then typographic punctuation and invisible characters) and stripped of TeX
wrappers -- ``\\text{}`` / ``\\textbf{}`` / ``\\mathrm{}`` and friends anywhere, ``$..$`` / ``\\(..\\)`` around the whole
snippet, nested ``\\boxed{}`` -- so "\\text{C}" (what the CoT entrypoint hands over after stripping the box) and
"\\boxed{\\text{C}}" (the agent's raw final answer) read identically. The chosen letter is then extracted in this order:
``\\boxed{X}`` (the LAST box, brace-balanced and scored on its own; a trailing unterminated "\\boxed{X" -- the remnant the
CoT entrypoint's greedy strip leaves from a two-box reply such as "A} was my first guess, but on reflection \\boxed{C" --
counts as the last box when it holds a letter, whereas empty boxes and a letterless trailing fragment, "... I'll write
\\boxed{", are noise; without any box, the text up to a stray unmatched "}" -- the remnant that strip leaves when prose
after the box holds a brace pair, "B}. Wait, the answer is C {x" -- is the box's content, so the prose after it is ignored
on both arms) -> explicit answer markers ("the answer is X", "Answer: X", "correct option (x)"; a bare "answer"
needs "is" / ":" / "=" / "-"; an undecided tail such as "the answer is C or D" is unparsed; a capital A immediately
followed by a lowercase word that begins an option text, as in "The answer is A basket", is an article and that option is
credited, while "The answer is B table" is B) -> a bare / leading delimited letter ("C", "(C)", "C.", "C) ..."; unparsed when
the text after a delimited label is exactly another option's text, "A. basket" when basket is option D) -> a leading label
before a capitalised sentence ("C The microwave is above the drawer."; unparsed when the sentence is another option's text)
-> the only standalone capital among the item's letters ("D (basket)", "In the image, D is nearest."; not
an "A" before a lowercase word) -> weak markers ("option X") -> a single "(X)" / "X." / final-token letter (each preceded
by the start, whitespace or "(", so "N/A" holds no letter) -> else an exact, case-insensitive match of the prediction (or
its final line, the boxed content, or the text after the last answer marker, each also with a leading "a" / "an" / "the"
removed -- a capital "A" only before a lowercase word, so "A The microwave ..." keeps its label) to one option text.
Unparsable predictions score 0 and are counted in ``unparsed_predictions``. Known limit: with two markers the last one
wins ("The answer is D. Is the answer B? No." reads B). Metrics: overall_accuracy, per_relation, per_subtask (direction /
distance), per_source, n_items, missing_predictions, unparsed_predictions, detailed_results. Nothing here depends on which
arm produced the text.

Reference: https://github.com/mengfeidu/EmbSpatial-Bench ; FlagEvalMM tasks/embspatial_bench.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from spatial_agent.evals.base import BaseBenchmark, BaseBenchmarkSample
from spatial_agent.evals.scoring import get_prediction, write_json, write_results_summary

RELATIONS = ["close", "far", "left", "right", "above", "under"]
SOURCES = ["mp3d", "ai2thor", "scannet"]
SUBTASKS = ["direction", "distance"]
SUBTASK_OF = {"close": "distance", "far": "distance", "left": "direction", "right": "direction",
              "above": "direction", "under": "direction"}
DATA_FILE = "embspatial_bench.json"
IMAGE_DIR = "images"

_LETTERS = "ABCD"
_LC = "[A-D]"
_LCI = "[A-Da-d]"

# Full-width / typographic punctuation and invisible characters -> ASCII, so "（C）", "Answer：C" or "C\u200b" parse. Applied
# after NFKC, which already maps full-width and enclosed letters / punctuation ("Ｃ", "Ⓒ", "⒞" -> "C", "C", "(c)") but leaves
# curly quotes, dashes and zero-width characters alone.
_PUNCT_NORMALISE = str.maketrans({
    "（": "(", "）": ")", "：": ":", "．": ".", "，": ",", "－": "-", "–": "-", "—": "-",
    "“": '"', "”": '"', "‘": "'", "’": "'", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00a0": " ",
})
# Explicit answer markers and their connector. A bare "answer" needs one ("is" / ":" / "=" / "-"), so "To answer A question
# ..." is not a marker; the qualified forms ("the answer", "final answer", "correct option", ...) take an optional one.
_STRONG_HEAD = (r"(?:(?i:final\s+answer|correct\s+answer|best\s+answer|the\s+answer|best\s+option|correct\s+option|"
                r"best\s+choice|correct\s+choice)\b\s*(?i:is|would\s+be|should\s+be)?\s*[:\-=]?\s*"
                r"|(?i:answer)\b\s*(?:(?i:is|would\s+be|should\s+be)\s*[:\-=]?|[:\-=])\s*)")
_WEAK_HEAD = r"(?i:option|choice)\b\s*(?i:is|would\s+be|should\s+be)?\s*[:\-=]?\s*"


# A letter that stands for an option is not glued to a word: not followed by a letter/digit, nor by a hyphen or an apostrophe and a
# letter/digit ("A-frame sign", "T-shirt", "B's"); such a letter is part of a word (benchmark-agnostic: "A-frame sign" is an option text
# in SAW-Bench's memory task, and a model that names it must be matched on the option text, not read as the label A).
_NOT_GLUED = r"(?![A-Za-z0-9])(?![-'’][A-Za-z0-9])"


def _marker_pattern(head: str) -> "re.Pattern[str]":
    """``head`` (marker words and connector) then "(x)", an upper-case X not glued to a word (see _NOT_GLUED), or a lower-case x
    only as the final token (so "answer is a chair" never yields A while "answer is a" / "answer: b." do)."""
    return re.compile(
        head + r"(?:\(\s*(" + _LCI + r")\s*\)|(" + _LC + r")" + _NOT_GLUED + r"|(" + _LCI + r")(?=[\s\.\!\)\,]*$))"
    )


_STRONG_RE = _marker_pattern(_STRONG_HEAD)
_WEAK_RE = _marker_pattern(_WEAK_HEAD)
_AFTER_MARKER_RE = re.compile(r"(?:answer|option|choice)\s*(?:is|:|=)?\s*", re.IGNORECASE)
# Two letters joined only by connectors ("A or B", "(A) / (B)", "C, D", "either A or B"): an undecided answer.
_UNDECIDED_RE = re.compile(
    r"(?<![A-Za-z0-9])\(?(" + _LC + r")\)?\s*(?:,\s*|/\s*|\b(?:or|and|nor|vs\.?|versus)\b\s*)+\(?(" + _LC + r")\)?(?![A-Za-z0-9])")
_STANDALONE_RE = re.compile(r"(?<![A-Za-z0-9])(?<![A-Za-z0-9][-'’])" + _LC + _NOT_GLUED)   # a letter standing alone (see _NOT_GLUED)
# What may precede a letter that stands for an option: the start, whitespace or "(" -- not "/", so "N/A" holds no letter.
_LETTER_START = r"(?:^|(?<=[\s(]))"
# TeX text wrappers (content without braces; applied repeatedly, so nested wrappers unwrap inside-out), math delimiters
# around a whole snippet, and the opening of a \boxed{} (closed by brace counting, so any nesting depth works).
_TEX_WRAP_RE = re.compile(
    r"\\(?:text|textbf|textit|textrm|texttt|textsf|mathrm|mathbf|mathit|mathsf|mathtt|operatorname)\s*\{([^{}]*)\}")
_MATH_DELIM_RE = re.compile(r"\A(?:\$\$(.*?)\$\$|\$([^$]*)\$|\\\((.*?)\\\)|\\\[(.*?)\\\])\Z", re.DOTALL)
_BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")
# A leading article on the raw (case-preserved) text: "an" / "the" in any case and a lowercase "a" before any word, but a
# capital "A" only before a lowercase word -- "A basket" is the option "basket", "A The microwave is above the drawer." keeps
# its label (see _letter_from_plain).
_ARTICLE_RE = re.compile(r"^(?:(?i:an|the)\s+|a\s+|A\s+(?=[a-z]))")


def _normalise(s: str) -> str:
    """NFKC (full-width / enclosed letters and punctuation -> ASCII) followed by the punctuation table."""
    return unicodedata.normalize("NFKC", str(s)).translate(_PUNCT_NORMALISE)


def _undecided(s: str) -> bool:
    """True when the text's last standalone letters are two different options joined only by connectors."""
    ms = list(_UNDECIDED_RE.finditer(s))
    if not ms or ms[-1].group(1) == ms[-1].group(2):
        return False
    return not _STANDALONE_RE.search(s[ms[-1].end():])


def _clean_text(s: str) -> str:
    """Free text with punctuation normalised, quotes / markdown removed, brackets and a trailing period stripped and
    whitespace collapsed; case is preserved (``_norm_text`` lower-cases it for the option-text comparison)."""
    s = re.sub(r"[\*`\"']", "", _normalise(s).strip())
    s = s.strip().strip("()[]").strip().rstrip(".").strip()
    return re.sub(r"\s+", " ", s)


def _norm_text(s: str) -> str:
    """Normalise free text for the option-text comparison (case, quotes, markdown, brackets, trailing period)."""
    return _clean_text(s).lower()


def _option_index(text: str, choices: Optional[List[str]]) -> Optional[int]:
    """Index of the single option whose normalised text equals the normalised ``text``; None otherwise."""
    if not choices:
        return None
    n = _norm_text(text)
    hits = [i for i, c in enumerate(choices) if n and _norm_text(c) == n]
    return hits[0] if len(hits) == 1 else None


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


def _unmatched_close(text: str) -> int:
    """Index of the first "}" in ``text`` that closes nothing (brace-balanced scan from the start, so "\\text{Square}" stays
    whole), or -1. Such a brace is the remnant the CoT entrypoint's greedy ``\\boxed{(.+)}`` strip leaves when the prose
    after the box holds a brace pair: "\\boxed{B}. Wait, the answer is C {x}" -> "B}. Wait, the answer is C {x"."""
    depth = 0
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if not depth:
                return i
            depth -= 1
    return -1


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


def _final_snippet(prediction: str) -> Tuple[str, str]:
    """The text that is read for an answer -> (snippet, kind). kind is "boxed" (content of the LAST complete ``\\boxed{}``),
    "boxed_fragment" (content of a trailing unterminated ``\\boxed{`` that holds a letter -- the remnant the CoT entrypoint's
    greedy strip leaves from a two-box reply -- which wins over any earlier complete box) or "plain" (no box: the whole text).
    A letterless trailing fragment after a complete box ("\\boxed{D} ... I'll write \\boxed{") is ignored in favour of that
    box, and empty boxes ("\\boxed{}", a bare trailing "\\boxed{") are cut off as noise, so the text before them is read.
    Text without any box that holds a stray unmatched "}" -- the remnant the greedy strip leaves when prose after the box
    holds a brace pair: "\\boxed{B}. Wait, the answer is C {x}" -> "B}. Wait, the answer is C {x" -- is cut at that brace
    (brace-balanced from the start, so "\\text{Square}}. Not Manhattan {x" keeps "Square" whole) and the part before it is
    the box's content (kind "boxed"), so the prose after it is ignored exactly as the agent path ignores prose after its box.
    Punctuation is normalised and TeX wrappers removed first, so "\\text{C}" (CoT path, box already stripped by the
    entrypoint) and "\\boxed{\\text{C}}" (agent path, raw) both yield "C"."""
    s = _unwrap_tex(_normalise(prediction or ""), peel_boxed=False)
    spans = _boxed_spans(s)
    if len(spans) > 1 and not spans[-1][3] and not _letter_from_plain(_unwrap_tex(spans[-1][2]))[0]:
        spans = spans[:-1]
    while spans and not _unwrap_tex(spans[-1][2]):
        s, spans = s[:spans[-1][0]].rstrip(), spans[:-1]
    if spans:
        return _unwrap_tex(spans[-1][2]), ("boxed" if spans[-1][3] else "boxed_fragment")
    cut = _unmatched_close(s)
    if cut >= 0:                                           # "B}. Wait, the answer is C {x": the box ended at that brace
        return _unwrap_tex(s[:cut]), "boxed"
    return s, "plain"


def _last_boxed(text: str) -> Optional[str]:
    """Content of the last ``\\boxed{...}`` (or trailing ``\\boxed{`` fragment), TeX wrappers removed, or None."""
    spans = _boxed_spans(text)
    return _unwrap_tex(spans[-1][2]) if spans else None


def _article_option(after: str, choices: Optional[List[str]]) -> str:
    """"The answer is A basket": ``after`` is the text following a marker letter A. When it starts with a lowercase word and
    its normalised form begins (word-bounded) with an option text, the A was an article -> that option's letter (longest
    option first); "" otherwise ("The answer is A because ..." keeps the letter)."""
    if not choices or not re.match(r"\s+[a-z]", after):
        return ""
    n = _norm_text(after)
    for t, i in sorted(((_norm_text(c), i) for i, c in enumerate(choices)), key=lambda ti: -len(ti[0])):
        if t and re.match(re.escape(t) + r"(?![a-z0-9])", n):
            return _LETTERS[i]
    return ""


def _marker_hit(s: str, m: "re.Match[str]", choices: Optional[List[str]], rule: str) -> Tuple[str, str]:
    """The letter a marker match ``m`` names -> (letter, rule). The text from that letter on must not be undecided ("the
    answer is C or D" -> ("", "undecided")); a bare capital A immediately followed by a lowercase word that begins an option
    text ("the answer is A basket") was an article and credits that option; any other letter is the label ("the answer is B
    table" -> B)."""
    gi = next(i for i in (1, 2, 3) if m.group(i))
    if _undecided(s[m.start(gi):]):
        return "", "undecided"
    if m.group(2) == "A":                            # a bare capital A (not "(a)" / a final lower-case token)
        opt = _article_option(s[m.end():], choices)
        if opt:
            return opt, "article_option_text"
    return m.group(gi).upper(), rule


def _letter_from_plain(text: str, choices: Optional[List[str]] = None) -> Tuple[str, str]:
    """Letter A-D from text without a ``\\boxed{}`` -> (letter, rule); ("", "") if none. Lower-case letters count only in
    unambiguous positions (bare letter, "(c)", leading "c." / "c)", final token after an answer marker); an undecided
    "A or B" (alone or after a marker) yields ("", "undecided"). A leading label -- delimited ("C. table", "C) ..") or a
    capital before a capitalised sentence ("C The microwave is above the drawer.") -- is the answer, unparsed
    (("", "label_text_conflict")) when the text after it is exactly another option's text ("A. Yes" on a yes / no item,
    "A The microwave .." naming option C); the only standalone capital among the item's letters is the answer ("D (basket)",
    "In the image, D is nearest.")
    unless it is an "A" before a lowercase word ("A basket is the closest object."). With ``choices``, a marker letter A
    immediately followed by a lowercase word that begins an option text ("the answer is A basket") is an article and yields
    that option."""
    s = re.sub(r"[\*_`\"']+", " ", text).strip()        # markdown emphasis / quotes
    if not s:
        return "", ""
    m = re.fullmatch(r"\(?\s*(" + _LCI + r")\s*[\)\.\:\!\,\}]?", s)                      # "C", "(C)", "C.", "c"
    if m:
        return m.group(1).upper(), "bare_letter"
    ms = list(_STRONG_RE.finditer(s))                                                      # "the answer is C" (last)
    if ms:
        return _marker_hit(s, ms[-1], choices, "answer_marker")
    if _undecided(s):                                                                      # "A or B" / "(A) or (B)" -> no answer
        return "", "undecided"
    m = re.match(r"\(?\s*(" + _LCI + r")\s*[\)\.\:\-\,\;\}](?![A-Za-z0-9])", s)          # "C. table", "(c) ..", "C) ..", "C, .."
    if m:
        idx = _option_index(s[m.end():], choices)
        if idx is not None and _LETTERS[idx] != m.group(1).upper():                        # "A. Yes" naming option B
            return "", "label_text_conflict"
        return m.group(1).upper(), "leading_letter"
    m = re.match(r"(" + _LC + r")\s+(?=[A-Z])", s)                                        # "C The microwave is above the drawer."
    if m:
        idx = _option_index(s[m.end():], choices)
        if idx is not None and _LETTERS[idx] != m.group(1):                                # "A The microwave .." naming option C
            return "", "label_text_conflict"
        return m.group(1), "leading_letter"
    own = _LETTERS[:len(choices)] if choices else _LETTERS                                 # the item's letters
    found = list(re.finditer(_LETTER_START + r"([" + own + r"])" + _NOT_GLUED, s))          # "D (basket)", "D is correct"; not "A-frame"
    if len(found) == 1 and not (found[0].group(1) == "A" and re.match(r"\s+[a-z]", s[found[0].end():])):
        return found[0].group(1), "unique_letter"
    ms = list(_WEAK_RE.finditer(s))                                                        # "option C" (last)
    if ms:
        return _marker_hit(s, ms[-1], choices, "option_marker")
    found = re.findall(r"\((" + _LC + r")\)", s)                                           # "... is (C)." (one letter only)
    if found and len(set(found)) == 1:
        return found[0].upper(), "parenthesised"
    found = re.findall(_LETTER_START + r"(" + _LC + r")[\.\:](?![A-Za-z0-9])", s)          # "... C." (last)
    if found:
        return found[-1].upper(), "letter_period"
    m = re.search(_LETTER_START + r"(" + _LC + r")[\.\)\!\,]?\s*$", s)                      # "I think it is C" (not "N/A")
    if m:
        return m.group(1).upper(), "final_token"
    clean = re.sub(r"[^A-Za-z]", "", s)
    if len(clean) == 1 and clean.upper() in _LETTERS:
        return clean.upper(), "single_letter_char"
    return "", ""


def extract_letter(prediction: str, choices: Optional[List[str]] = None) -> Tuple[str, str]:
    """Option letter A-D from a model output -> (letter, rule). The text is NFKC-normalised and TeX wrappers are removed
    first ("\\text{C}" == "C" == "Ｃ"). A ``\\boxed{}`` answer is final: only the content of the last box (or of a trailing
    unterminated "\\boxed{X" fragment that holds a letter) is inspected (rule prefixed "boxed:" / "boxed_fragment:"), and a
    box without a letter yields ("", "boxed_no_letter"). ``choices`` (optional) enables the option-aware rules: "the answer
    is A basket" -> the option "basket"; "A The microwave is above the drawer." is unparsed when that sentence is not
    option A; the unique-letter rule counts only the item's letters."""
    if not prediction:
        return "", ""
    snippet, kind = _final_snippet(prediction)
    if kind == "plain":
        return _letter_from_plain(snippet, choices) if snippet else ("", "")
    letter, rule = _letter_from_plain(snippet, choices)
    prefix = "boxed:" if kind == "boxed" else "boxed_fragment:"
    return (letter, prefix + rule) if letter else ("", "boxed_no_letter")


def resolve_choice(prediction: str, choices: List[str]) -> Tuple[str, str]:
    """Letter extraction, then an exact (normalised) option-text match on the whole text, its final line, the boxed content
    or the text after the last answer marker (each also with a leading "a" / "an" / "the" removed -- a capital "A" only
    before a lowercase word, so the boxed "A basket" resolves while "A The microwave ..." keeps its label) -> (letter, rule);
    ("", "unparsed") if nothing is unambiguous."""
    letter, rule = extract_letter(prediction, choices)
    if letter:
        return letter, rule
    if not prediction or not choices:
        return "", "unparsed"
    base, _kind = _final_snippet(prediction)
    lines = [ln for ln in base.splitlines() if ln.strip()]
    cands = [base] + ([lines[-1]] if lines else [])
    ms = list(_AFTER_MARKER_RE.finditer(base))
    if ms:
        cands.append(base[ms[-1].end():])
    for cand in cands:
        clean = _clean_text(cand)
        for c2 in (clean, _ARTICLE_RE.sub("", clean)):
            idx = _option_index(c2, choices)
            if idx is not None:
                return _LETTERS[idx], "option_text"
    return "", "unparsed"


@dataclass
class EmbSpatialSample(BaseBenchmarkSample):
    """One EmbSpatial-Bench item. ``choices`` holds the four option texts (appended as A-D by the entrypoints), so the
    question text itself never lists them."""

    choices: List[str] = field(default_factory=list)
    data_source: str = ""        # mp3d | ai2thor | scannet
    scene_id: str = ""
    relation: str = ""           # close | far | left | right | above | under  (== question_type)
    subtask: str = ""            # distance (close / far) | direction (left / right / above / under)
    answer_index: int = -1       # gold option index 0-3


class EmbSpatialBench(BaseBenchmark):
    """EmbSpatial-Bench loader and letter-accuracy scorer."""

    data_specific_prompt = "Answer with the option's letter from the given choices directly."

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None):
        self._image_dir = os.path.join(os.path.abspath(data_path), IMAGE_DIR)
        super().__init__(data_path, question_type)

    # ── loading ──────────────────────────────────────────────────────────

    def _image_path(self, question_id: str) -> str:
        return os.path.join(self._image_dir, f"{question_id}.jpg")

    @staticmethod
    def _image_ok(path: str) -> bool:
        try:
            return os.path.getsize(path) > 0
        except OSError:
            return False

    def _write_image(self, question_id: str, b64: str) -> None:
        """Decode one embedded JPEG and persist it atomically (pid-unique tmp + rename, four filesystem ops), so concurrent
        first-time loaders (the two arms, a job array) never see a half-written file."""
        import base64
        final = self._image_path(question_id)
        tmp = os.path.join(self._image_dir, f"{question_id}.{os.getpid()}.tmp.jpg")
        try:
            with open(tmp, "wb") as f:
                f.write(base64.b64decode(b64))
            os.replace(tmp, final)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def _dump_missing_images(self, items: List[Dict[str, Any]]) -> int:
        """Write every embedded image that is not on disk yet (all items, filtered or not, so later loads are cheap).
        The writes are IO-latency bound on a network filesystem, so they run on a small thread pool. Returns #written."""
        from concurrent.futures import ThreadPoolExecutor
        missing = [(str(row["question_id"]).strip(), row["image"]) for row in items
                   if not self._image_ok(self._image_path(str(row["question_id"]).strip()))]
        if not missing:
            return 0
        os.makedirs(self._image_dir, exist_ok=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(lambda qi: self._write_image(*qi), missing))
        return len(missing)

    def _wants(self, relation: str, subtask: str, source: str) -> bool:
        """question_type filter: relation, subtask (direction / distance) or data source, case-insensitively."""
        if not self.question_type_filter:
            return True
        wanted = {str(q).strip().lower() for q in self.question_type_filter}
        return bool({relation.lower(), subtask.lower(), source.lower()} & wanted)

    def read_data(self) -> None:
        self.data_path = os.path.abspath(self.data_path)
        path = os.path.join(self.data_path, DATA_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"EmbSpatial-Bench data not found: {path}. Download embspatial_bench.json from HF "
                f"Phineas476/EmbSpatial-Bench into {self.data_path}/")
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
        if not isinstance(items, list):
            raise ValueError(f"EmbSpatial-Bench: expected a JSON list in {path}, got {type(items).__name__}")

        n_written = self._dump_missing_images(items)
        seen = set()
        for row in items:
            qid = str(row["question_id"]).strip()
            if qid in seen:
                raise ValueError(f"EmbSpatial-Bench: duplicate question_id {qid!r}")
            seen.add(qid)
            relation = str(row["relation"]).strip().lower()
            if relation not in SUBTASK_OF:
                raise ValueError(f"EmbSpatial-Bench: unknown relation {relation!r} (id {qid})")
            source = str(row["data_source"]).strip().lower()
            if source not in SOURCES:
                raise ValueError(f"EmbSpatial-Bench: unknown data_source {source!r} (id {qid})")
            options = [str(o).strip() for o in row["answer_options"]]
            idx = int(row["answer"])
            if len(options) != 4 or not 0 <= idx < 4:
                raise ValueError(f"EmbSpatial-Bench: item {qid} has {len(options)} options / answer index {idx}")
            subtask = SUBTASK_OF[relation]

            img_path = self._image_path(qid)
            if not self._wants(relation, subtask, source):
                continue
            self.data.append(EmbSpatialSample(
                sample_id=qid,
                question=str(row["question"]).strip(),
                question_type=relation,
                images=[img_path],
                answer=_LETTERS[idx],
                choices=options,
                data_source=source,
                scene_id=str(row.get("scene_id") or ""),
                relation=relation,
                subtask=subtask,
                answer_index=idx,
            ))

        if n_written:
            print(f"[EmbSpatialBench] Extracted {n_written} embedded images to {self._image_dir}")
        print(f"[EmbSpatialBench] Loaded {len(self.data)} samples from {path}")

    # ── scoring ──────────────────────────────────────────────────────────

    def extract_answer(self, prediction: str) -> str:
        """Return the predicted option letter (A-D) or "" if unparsable (option-text fallback needs the sample)."""
        return extract_letter(prediction)[0]

    def score_item(self, sample: EmbSpatialSample, prediction: str) -> Dict[str, Any]:
        letter, rule = resolve_choice(prediction or "", list(getattr(sample, "choices", []) or []))
        gold = str(sample.answer).strip().upper()
        ok = bool(letter) and letter == gold
        return {"gold": gold, "parsed": letter, "parsed_rule": rule, "correct": ok, "score": 1.0 if ok else 0.0}

    def evaluate_single(self, sample: BaseBenchmarkSample, prediction: str) -> Optional[float]:
        return self.score_item(sample, prediction)["score"]

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        """Micro letter accuracy over self.data plus relation / subtask / source tables."""
        per_relation: Dict[str, Dict[str, int]] = {}
        per_subtask: Dict[str, Dict[str, int]] = {}
        per_source: Dict[str, Dict[str, int]] = {}
        detailed: List[Dict[str, Any]] = []
        missing = unparsed = 0
        gold_counts: Dict[str, int] = {}

        def _bump(table: Dict[str, Dict[str, int]], key: str, ok: bool) -> None:
            st = table.setdefault(key, {"correct": 0, "total": 0})
            st["total"] += 1
            st["correct"] += int(ok)

        for s in self.data:
            raw = get_prediction(predictions, s.sample_id, default=None)
            if raw is None:
                missing += 1
                raw = ""
            r = self.score_item(s, raw)
            if not r["parsed"]:
                unparsed += 1
            gold_counts[r["gold"]] = gold_counts.get(r["gold"], 0) + 1
            _bump(per_relation, s.relation, r["correct"])
            _bump(per_subtask, s.subtask, r["correct"])
            _bump(per_source, s.data_source, r["correct"])
            detailed.append({
                "sample_id": s.sample_id, "relation": s.relation, "subtask": s.subtask, "data_source": s.data_source,
                "scene_id": s.scene_id, "gold": r["gold"], "gold_text": s.choices[s.answer_index] if s.choices else "",
                "parsed": r["parsed"], "parsed_rule": r["parsed_rule"], "correct": r["correct"], "score": r["score"],
                "prediction": raw,
            })

        def _table(stats: Dict[str, Dict[str, int]], order: List[str]) -> Dict[str, Dict[str, Any]]:
            keys = [k for k in order if k in stats] + sorted(set(stats) - set(order))
            return {k: {"accuracy": stats[k]["correct"] / max(stats[k]["total"], 1),
                        "correct": stats[k]["correct"], "total": stats[k]["total"]} for k in keys}

        total = len(detailed)
        correct = sum(int(d["correct"]) for d in detailed)
        best_letter = max(sorted(gold_counts), key=gold_counts.get) if gold_counts else ""   # ties -> letter order
        results: Dict[str, Any] = {
            "total_samples": total,
            "correct_samples": correct,
            "overall_accuracy": correct / max(total, 1),
            "overall_aggregation": "micro letter accuracy over loaded items (official FlagEvalMM rule); strata are plain means",
            "n_items": total,
            "missing_predictions": missing,       # ids absent from the prediction dict (scored 0, also counted as unparsed)
            "unparsed_predictions": unparsed,     # predictions (incl. empty / missing) that yield no option letter
            "chance_accuracy": 0.25,
            "gold_letter_prior": {
                "counts": {k: gold_counts[k] for k in sorted(gold_counts)},
                "best_constant_letter": best_letter,
                "best_constant_accuracy": (gold_counts[best_letter] / total) if total else 0.0,
            },
            "per_relation": _table(per_relation, RELATIONS),
            "per_subtask": _table(per_subtask, SUBTASKS),
            "per_source": _table(per_source, SOURCES),
            "detailed_results": detailed,
        }
        if output_dir:
            write_results_summary(output_dir, results)
            write_json(os.path.join(output_dir, "results_details.json"), detailed)
        self.pretty_print_results(results)
        return results

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        print(f"\n{'=' * 70}")
        print("EmbSpatial-Bench Results")
        print(f"{'=' * 70}")
        print(f"Items: {results['total_samples']}  Correct: {results['correct_samples']}  "
              f"Accuracy: {results['overall_accuracy'] * 100:.2f}%  (chance 25.0%, majority-letter "
              f"{results['gold_letter_prior']['best_constant_accuracy'] * 100:.1f}%, "
              f"unparsed {results['unparsed_predictions']}, missing {results['missing_predictions']})")
        for title, key in (("Relation", "per_relation"), ("Subtask", "per_subtask"), ("Source", "per_source")):
            table = results.get(key, {})
            if not table:
                continue
            print(f"\n{title:<20s} {'Acc':>8s} {'Correct':>8s} {'Total':>6s}")
            print(f"{'-' * 20} {'-' * 8} {'-' * 8} {'-' * 6}")
            for name, st in table.items():
                print(f"{name:<20s} {st['accuracy'] * 100:>7.2f}% {st['correct']:>8d} {st['total']:>6d}")
        print(f"{'=' * 70}\n")
