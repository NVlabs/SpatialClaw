"""SAW-Bench (Li et al., ICML 2026; arXiv 2602.16682) -- data loader, 32-frame policy and letter-accuracy scorer.

SAW-Bench (Situated Awareness in the Real World) evaluates observer-centric situated awareness from egocentric video:
2,071 multiple-choice questions over real-world clips recorded with Ray-Ban Meta smart glasses, in six tasks.

    task          n    options       what it probes
    localization  200  3             where am I within the space (corner / side / center)
    direction     834  4             where is the start / end position relative to my heading (two questions per clip)
    shape         546  4             shape of the travelled trajectory
    revplan       229  4             how to get back to the starting point
    affordance    162  2 (yes / no)  is an action feasible from my pose (1-4 questions per clip, 68 clips)
    memory        100  4 (4 rows: 2) what changed between two visits (one mp4 made of two concatenated clips)
    setting       indoor 767 / outdoor 1,304

Data layout (``data/SAW-Bench/``, HF ``ucsbai/SAW-Bench``, CC BY 4.0; the dataset card asks users not to identify or re-identify people in the
clips and not to use the data for face recognition or surveillance):
    data/all.parquet                              2,071 rows: question, options (list[str]), ground_truth (option text), answer
                                                  (index into options), key ("<scene>_<video>"), scene_category (indoor / outdoor),
                                                  task, id (0-based row index WITHIN its task; not unique across tasks)
    data/<task>.parquet                           the same rows split per task (not read here)
    videos_compressed/Scene_<scene>/<key>.mp4     853 H.264 clips, portrait, 800 px high and 594-606 px wide per clip (the cached JPEGs keep the native size), 30 fps, 4.6-71 s (median 28.6 s), no audio;
                                                  785 are referenced (clips are shared across tasks: 546 keys serve 2-3 tasks)

Sample: sample_id = "<task>_<id>" (e.g. "direction_17"); question = the question text verbatim; ``choices`` = the option texts in
dataset order (both entrypoints append them as "A. .." lines, so the question itself never lists them); answer = the gold letter
chr(65 + answer index), verified against ``ground_truth`` at load time; question_type = task; extra fields task, video_key, scene,
setting, n_options, answer_index, gold_text, row_id. ``data_specific_prompt`` is the answer-format sentence "Answer with the
option's letter from the given choices directly.", the same for every task.

Frames. The dataset configs set ``video_max_fps`` 2, so the shared ffmpeg extraction (``.frame_cache/`` next to the
clip, written once, reused by both arms and by every task that shares the clip) holds about two frames per second (57 for a 28.6-s
clip). ``_extract_frames`` then returns exactly min(32, n) uniformly spaced frames: positions round(i * (n - 1) / 31) for
i = 0..31 (Python round; first and last frame included), or every frame when n <= 32. Both entrypoints keep every frame of a
<= 32-frame list (``run.py``: round(i * (n - 1) / 31) is the identity for n = 32; ``cot_baseline.py``: int(i * n / 32) likewise), so
the two arms see identical frames -- the paper's fixed-32-frame protocol. ``frame_indices`` are the kept frames' indices in the
source clip; ``fps`` / ``total_video_frames`` describe the source clip (duration = total / fps). A missing clip raises instead of
yielding an empty frame list, so an arm records a visible failure rather than answering without video.

Scoring (``evaluate_single`` / ``evaluate``): letter accuracy, strict parse, with the same extraction stages as embspatial.py
(copied verbatim so the module is self-contained; keep the two copies in sync). The text is
first normalised (full-width punctuation, invisible characters) and TeX wrappers are removed (``\\text{}`` / ``\\textbf{}`` /
``\\mathrm{}`` ..., ``$..$`` / ``\\(..\\)`` around the whole snippet, nested ``\\boxed{}``), so "\\text{C}" (what the CoT
entrypoint hands over after stripping the box) and "\\boxed{\\text{C}}" (the agent's raw final answer) read identically. The letter
is then taken from the LAST ``\\boxed{}`` (brace-balanced; a trailing unterminated "\\boxed{X" -- the remnant the CoT entrypoint's
greedy strip leaves from a two-box reply -- wins; without any box, the text up to a stray unmatched "}" -- the remnant that strip
leaves when prose after the box holds a brace pair, "B}. Wait, the answer is C {x" -- is the box's content, so the prose after it
is ignored on both arms) and scored on its own; without a box: explicit answer markers ("the answer is X", "Answer: X"; a
capitalised article before an option text, "The answer is A backpack", credits that option) -> a bare / leading delimited letter
("C", "(C)", "C.", "C) ..."; unparsed when the text after a delimited label is exactly another option's text, "A. Yes" on a yes / no
item) -> weak markers ("option X") -> "(X)" / "X." / final-token letter -> else an exact,
case-insensitive match of the prediction (or its final line, the boxed content, or the text after the last answer marker, each
also without a leading article) to one option text ("Yes", "Front left", "Chair"). A letter beyond the item's options ("D" on a
yes/no item) is wrong and counted in ``out_of_range_predictions``; unparsable predictions score 0 and are counted in
``unparsed_predictions``. Declared deviation: the official pipeline's GPT-4o-mini parsing fallback is NOT used. Metrics:
overall_accuracy (micro), per_task (accuracy, correct, total / n, chance = mean of 1 / n_options, majority letter), per_task_chance,
per_task_n, per_setting, per_n_options, missing / unparsed / out-of-range counts, gold-letter prior, detailed_results. Nothing here
depends on which arm produced the text.

Reference: https://github.com/UCSB-AI/SAW-Bench ; https://sawbench.github.io/ ; HF ucsbai/SAW-Bench README.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from spatial_agent.evals.base import BaseBenchmark, BaseBenchmarkSample, LazyVideoSample, VideoFrameBenchmarkMixin
from spatial_agent.evals.scoring import get_prediction, write_json, write_results_summary

TASKS = ["localization", "direction", "shape", "revplan", "affordance", "memory"]
SETTINGS = ["indoor", "outdoor"]
DATA_FILE = os.path.join("data", "all.parquet")
VIDEO_DIR = "videos_compressed"
MAX_FRAMES = 32                      # frames returned per clip (the paper's fixed-32-frame protocol)
DECLARED_VIDEO_MAX_FPS = 2.0         # the dataset configs' extraction cap (sawbench.json / sawbench_c1000.json)
ANSWER_PROMPT = "Answer with the option's letter from the given choices directly."

_LETTERS = "ABCD"                    # items have 2-4 options
_LC = "[A-D]"
_LCI = "[A-Da-d]"

# ── letter extraction: the stages of spatial_agent/evals/embspatial.py, copied verbatim ──────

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


# ── frame policy ─────────────────────────────────────────────────────────────

def uniform_frame_positions(n: int, k: int = MAX_FRAMES) -> List[int]:
    """Positions (into a list of n extracted frames) of the frames kept: all n when n <= k, else the k inclusive-uniform
    positions round(i * (n - 1) / (k - 1)), i = 0..k-1 (Python round) -- the same rule ``run.py`` applies to a longer list,
    so the agent arm's key frames are exactly these frames and the CoT arm (int(i * n / k) on a k-frame list) keeps them all."""
    if n <= k:
        return list(range(n))
    return [round(i * (n - 1) / (k - 1)) for i in range(k)]


# ── sample ───────────────────────────────────────────────────────────────────

@dataclass
class SAWBenchSample(LazyVideoSample):
    """One SAW-Bench question. ``choices`` holds the option texts (appended as A.. by the entrypoints), so the question text
    never lists them; frames are extracted lazily from ``video`` by ``SAWBench._extract_frames``."""

    choices: List[str] = field(default_factory=list)
    task: str = ""               # localization | direction | shape | revplan | affordance | memory  (== question_type)
    video_key: str = ""          # "<scene>_<video>", the clip's file stem
    scene: str = ""              # "<scene>" (the directory is Scene_<scene>)
    setting: str = ""            # indoor | outdoor
    n_options: int = 0           # 2-4
    answer_index: int = -1       # gold option index
    gold_text: str = ""          # the parquet's ground_truth (== choices[answer_index])
    row_id: int = -1             # the parquet's per-task id


class SAWBench(VideoFrameBenchmarkMixin, BaseBenchmark):
    """SAW-Bench loader (32-frame policy) and letter-accuracy scorer."""

    data_specific_prompt = ANSWER_PROMPT

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None, strict_videos: bool = False):
        from spatial_agent.config import get_config
        self._config = get_config()   # VideoFrameBenchmarkMixin reads video_max_fps / video_frame_resize_short_edge from it
        self._strict_videos = strict_videos
        self.missing_videos: List[str] = []
        cap = getattr(self._config, "video_max_fps", None)
        if not cap:
            print(f"[SAWBench] WARNING: config.video_max_fps is unset; the dataset configs use {DECLARED_VIDEO_MAX_FPS:g} "
                  f"(dataset configs sawbench*.json). Extraction at the native 30 fps would cache ~900 JPEGs per clip.")
        elif float(cap) != DECLARED_VIDEO_MAX_FPS:
            print(f"[SAWBench] WARNING: config.video_max_fps = {cap} differs from the declared {DECLARED_VIDEO_MAX_FPS:g}; the shared "
                  f".frame_cache is keyed by clip path only, so mixed caps would mix frame grids across runs.")
        super().__init__(data_path, question_type)

    # ── frames ───────────────────────────────────────────────────────────

    def _extract_frames(self, video_path: str):
        """Shared extraction (fps-capped, cached next to the clip), then exactly min(32, n) inclusive-uniform frames."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"SAW-Bench clip not found: {video_path} (videos_compressed/ incomplete?)")
        frames, frame_indices, fps, total = super()._extract_frames(video_path)
        if not frames:
            raise RuntimeError(f"SAW-Bench: no frames extracted from {video_path} (ffmpeg failure; check the .frame_cache entry)")
        n = len(frames)
        cap = getattr(self._config, "video_max_fps", None)
        if cap and fps and total and n > float(cap) * (total / fps) + 3:
            print(f"[SAWBench] WARNING: {os.path.basename(video_path)}: {n} cached frames for a {total / fps:.1f}-s clip exceed the "
                  f"{cap}-fps cap; the .frame_cache entry was probably written without the cap -- clear it to re-extract.")
        pos = uniform_frame_positions(n, MAX_FRAMES)
        kept = [frames[p] for p in pos]
        kept_idx = [frame_indices[p] for p in pos] if len(frame_indices) == n else pos
        return kept, kept_idx, fps, total

    # ── loading ──────────────────────────────────────────────────────────

    def _video_path(self, key: str, scene: str) -> str:
        return os.path.join(self.data_path, VIDEO_DIR, f"Scene_{scene}", f"{key}.mp4")

    def _wants(self, task: str, setting: str) -> bool:
        """question_type filter: task names and/or settings (indoor / outdoor), case-insensitively."""
        if not self.question_type_filter:
            return True
        wanted = {str(q).strip().lower() for q in self.question_type_filter}
        return bool({task.lower(), setting.lower()} & wanted)

    def read_data(self) -> None:
        self.data_path = os.path.abspath(self.data_path)
        path = os.path.join(self.data_path, DATA_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"SAW-Bench data not found: {path}. Download HF ucsbai/SAW-Bench (data/*.parquet + videos_compressed/) into "
                f"{self.data_path}/")
        df = pd.read_parquet(path)
        required = {"question", "options", "ground_truth", "answer", "key", "scene_category", "task", "id"}
        if not required <= set(df.columns):
            raise ValueError(f"SAW-Bench: {path} lacks columns {sorted(required - set(df.columns))}")

        seen = set()
        missing: List[str] = []
        for row in df.to_dict("records"):
            task = str(row["task"]).strip().lower()
            if task not in TASKS:
                raise ValueError(f"SAW-Bench: unknown task {row['task']!r} (id {row['id']})")
            sid = f"{task}_{int(row['id'])}"
            if sid in seen:
                raise ValueError(f"SAW-Bench: duplicate (task, id) {sid!r}")
            seen.add(sid)
            options = [str(o).strip() for o in list(row["options"])]
            idx = int(row["answer"])
            if not 2 <= len(options) <= len(_LETTERS) or not 0 <= idx < len(options):
                raise ValueError(f"SAW-Bench: item {sid} has {len(options)} options / answer index {idx}")
            gold_text = str(row["ground_truth"]).strip()
            if options[idx] != gold_text:
                raise ValueError(f"SAW-Bench: item {sid}: options[{idx}] = {options[idx]!r} but ground_truth = {gold_text!r}")
            key = str(row["key"]).strip()
            m = re.fullmatch(r"(\d+)_(\d+)", key)
            if not m:
                raise ValueError(f"SAW-Bench: item {sid} has an unexpected video key {key!r} (expected '<scene>_<video>')")
            scene = m.group(1)
            setting = str(row["scene_category"]).strip().lower()
            if setting not in SETTINGS:
                raise ValueError(f"SAW-Bench: item {sid} has an unknown scene_category {row['scene_category']!r}")
            if not self._wants(task, setting):
                continue
            video = self._video_path(key, scene)
            if not os.path.exists(video):
                missing.append(sid)
            self.data.append(SAWBenchSample(
                sample_id=sid,
                question=str(row["question"]).strip(),
                question_type=task,
                images=[],
                answer=_LETTERS[idx],
                video=video,
                choices=options,
                task=task,
                video_key=key,
                scene=scene,
                setting=setting,
                n_options=len(options),
                answer_index=idx,
                gold_text=gold_text,
                row_id=int(row["id"]),
                _bench_ref=self,
            ))

        self.missing_videos = missing
        if missing:
            msg = (f"SAW-Bench: {len(missing)} of {len(self.data)} loaded items have no clip under {os.path.join(self.data_path, VIDEO_DIR)} "
                   f"(e.g. {missing[:5]}); their frame extraction raises at run time")
            if self._strict_videos:
                raise FileNotFoundError(msg)
            print(f"[SAWBench] WARNING: {msg}")
        print(f"[SAWBench] Loaded {len(self.data)} items from {path}; clips under {os.path.join(self.data_path, VIDEO_DIR)}")

    # ── scoring ──────────────────────────────────────────────────────────

    def extract_answer(self, prediction: str) -> str:
        """Return the predicted option letter (A-D) or "" if unparsable (the option-text fallback needs the sample)."""
        return extract_letter(prediction)[0]

    def score_item(self, sample: SAWBenchSample, prediction: str) -> Dict[str, Any]:
        choices = list(getattr(sample, "choices", []) or [])
        letter, rule = resolve_choice(prediction or "", choices)
        gold = str(sample.answer).strip().upper()
        n_opt = int(getattr(sample, "n_options", 0) or len(choices) or len(_LETTERS))
        out_of_range = bool(letter) and letter not in _LETTERS[:n_opt]
        if out_of_range:
            rule = f"{rule}:out_of_range"
        ok = bool(letter) and not out_of_range and letter == gold
        return {"gold": gold, "parsed": letter, "parsed_rule": rule, "out_of_range": out_of_range,
                "correct": ok, "score": 1.0 if ok else 0.0}

    def evaluate_single(self, sample: BaseBenchmarkSample, prediction: str) -> Optional[float]:
        return self.score_item(sample, prediction)["score"]

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        """Micro letter accuracy over self.data plus task / setting / option-count tables (with per-task chance)."""
        per_task: Dict[str, Dict[str, Any]] = {}
        per_setting: Dict[str, Dict[str, int]] = {}
        per_nopt: Dict[str, Dict[str, int]] = {}
        detailed: List[Dict[str, Any]] = []
        missing = unparsed = out_of_range = 0
        gold_counts: Dict[str, int] = {}
        chance_sum = 0.0

        def _bump(table: Dict[str, Dict[str, Any]], key: str, ok: bool) -> Dict[str, Any]:
            st = table.setdefault(key, {"correct": 0, "total": 0})
            st["total"] += 1
            st["correct"] += int(ok)
            return st

        for s in self.data:
            raw = get_prediction(predictions, s.sample_id, default=None)
            if raw is None:
                missing += 1
                raw = ""
            r = self.score_item(s, raw)
            if not r["parsed"]:
                unparsed += 1
            if r["out_of_range"]:
                out_of_range += 1
            gold_counts[r["gold"]] = gold_counts.get(r["gold"], 0) + 1
            chance_sum += 1.0 / max(s.n_options, 1)
            st = _bump(per_task, s.task, r["correct"])
            st["chance_sum"] = st.get("chance_sum", 0.0) + 1.0 / max(s.n_options, 1)
            st.setdefault("gold_counts", {})
            st["gold_counts"][r["gold"]] = st["gold_counts"].get(r["gold"], 0) + 1
            _bump(per_setting, s.setting, r["correct"])
            _bump(per_nopt, str(s.n_options), r["correct"])
            detailed.append({
                "sample_id": s.sample_id, "task": s.task, "video_key": s.video_key, "scene": s.scene, "setting": s.setting,
                "n_options": s.n_options, "gold": r["gold"], "gold_text": s.gold_text, "parsed": r["parsed"],
                "parsed_rule": r["parsed_rule"], "out_of_range": r["out_of_range"], "correct": r["correct"], "score": r["score"],
                "prediction": raw,
            })

        def _order(stats: Dict[str, Any], order: List[str]) -> List[str]:
            return [k for k in order if k in stats] + sorted(set(stats) - set(order))

        task_table: Dict[str, Dict[str, Any]] = {}
        for t in _order(per_task, TASKS):
            st = per_task[t]
            gc = st["gold_counts"]
            maj = max(gc, key=lambda k: (gc[k], -_LETTERS.index(k))) if gc else ""
            task_table[t] = {
                "accuracy": st["correct"] / max(st["total"], 1), "correct": st["correct"], "total": st["total"], "n": st["total"],
                "chance": st["chance_sum"] / max(st["total"], 1),
                "majority_letter": maj, "majority_letter_accuracy": (gc[maj] / st["total"]) if maj else 0.0,
                "gold_letter_counts": {k: gc[k] for k in sorted(gc)},
            }

        def _table(stats: Dict[str, Dict[str, int]], order: List[str]) -> Dict[str, Dict[str, Any]]:
            return {k: {"accuracy": stats[k]["correct"] / max(stats[k]["total"], 1),
                        "correct": stats[k]["correct"], "total": stats[k]["total"]} for k in _order(stats, order)}

        total = len(detailed)
        correct = sum(int(d["correct"]) for d in detailed)
        best_letter = max(gold_counts, key=lambda k: (gold_counts[k], -_LETTERS.index(k))) if gold_counts else ""
        results: Dict[str, Any] = {
            "total_samples": total,
            "correct_samples": correct,
            "overall_accuracy": correct / max(total, 1),
            "overall_aggregation": "micro letter accuracy over loaded items (strict parse, no LLM fallback -- declared deviation); "
                                   "strata are plain means",
            "n_items": total,
            "missing_predictions": missing,           # ids absent from the prediction dict (scored 0, also counted as unparsed)
            "unparsed_predictions": unparsed,         # predictions (incl. empty / missing) that yield no option letter
            "out_of_range_predictions": out_of_range,  # a letter beyond the item's options (e.g. "D" on a yes/no item): wrong
            "chance_accuracy": chance_sum / max(total, 1),   # mean of 1 / n_options over the loaded items
            "gold_letter_prior": {
                "counts": {k: gold_counts[k] for k in sorted(gold_counts)},
                "best_constant_letter": best_letter,
                "best_constant_accuracy": (gold_counts[best_letter] / total) if total else 0.0,
            },
            "per_task": task_table,
            "per_task_chance": {t: v["chance"] for t, v in task_table.items()},
            "per_task_n": {t: v["n"] for t, v in task_table.items()},
            "per_setting": _table(per_setting, SETTINGS),
            "per_n_options": _table(per_nopt, ["2", "3", "4"]),
            "detailed_results": detailed,
        }
        if output_dir:
            write_results_summary(output_dir, results)
            write_json(os.path.join(output_dir, "results_details.json"), detailed)
        self.pretty_print_results(results)
        return results

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        print(f"\n{'=' * 78}")
        print("SAW-Bench Results")
        print(f"{'=' * 78}")
        print(f"Items: {results['total_samples']}  Correct: {results['correct_samples']}  "
              f"Accuracy: {results['overall_accuracy'] * 100:.2f}%  (chance {results['chance_accuracy'] * 100:.1f}%, majority-letter "
              f"{results['gold_letter_prior']['best_constant_accuracy'] * 100:.1f}%, unparsed {results['unparsed_predictions']}, "
              f"out-of-range {results['out_of_range_predictions']}, missing {results['missing_predictions']})")
        table = results.get("per_task", {})
        if table:
            print(f"\n{'Task':<14s} {'Acc':>8s} {'Chance':>7s} {'Major.':>7s} {'Correct':>8s} {'Total':>6s}")
            print(f"{'-' * 14} {'-' * 8} {'-' * 7} {'-' * 7} {'-' * 8} {'-' * 6}")
            for name, st in table.items():
                print(f"{name:<14s} {st['accuracy'] * 100:>7.2f}% {st['chance'] * 100:>6.1f}% {st['majority_letter_accuracy'] * 100:>6.1f}% "
                      f"{st['correct']:>8d} {st['total']:>6d}")
        for title, key in (("Setting", "per_setting"), ("Options", "per_n_options")):
            table = results.get(key, {})
            if not table:
                continue
            print(f"\n{title:<14s} {'Acc':>8s} {'Correct':>8s} {'Total':>6s}")
            print(f"{'-' * 14} {'-' * 8} {'-' * 8} {'-' * 6}")
            for name, st in table.items():
                print(f"{name:<14s} {st['accuracy'] * 100:>7.2f}% {st['correct']:>8d} {st['total']:>6d}")
        print(f"{'=' * 78}\n")
