"""MV-RoboBench (ICLR 2026; HF ``AaronFengZY24/MV_Robobench``) -- data loader and letter-accuracy scorer.

MV-RoboBench evaluates multi-view spatial understanding and robotic reasoning in manipulation scenes: 1,708 five-option
multiple-choice items over synchronized camera views from AgiBot World (3 views: left gripper / head / right gripper) and
BridgeData V2 (4 views), in eight subtasks grouped into two strata:

    spatial  861   spatial_cross_view_matching 200 (120 + 80) · spatial_distance_judgement 201 (120 + 81) ·
                   spatial_viewpoint_identification 256 (AgiWorld only) · spatial_3d_spatial_consistency 204 (125 + 79)
    robotic  847   robotic_action_planning 204 (124 + 80) · robotic_affordance_recognition 209 (128 + 81) ·
                   robotic_step_execution 234 (154 + 80) · robotic_trajectory_selection 200 (120 + 80)
    source         agiworld 1,147 (3 views; viewpoint identification: 1 query image + 5 candidate images) / bridgev2 561 (4 views)

Data layout (``data/MV-RoboBench/``, HF snapshot revision 869ea11: 1,708 QA.json + 6,453 PNG + .gitattributes; no licence tag --
the sources are AgiBot World CC BY-NC-SA and BridgeData V2 CC BY):
    {agiworld|bridgev2}/<subtask>/QA###/QA.json     one item per folder; sibling PNGs view1..view{3|4}.png, or q.png + a1..a5.png
    QA.json fields: images [{path ("./view1.png"), illustration}], question, options {"A".."E": text}, correct (letter),
                    type ("spatial" | "robotic" -- the STRATUM, not the subtask; the subtask is the folder name)
    illustrations:  AgiWorld "left gripper view" / "head view" / "right gripper view"; BridgeV2 "view1".."view4" (trajectory
                    selection: "View 0".."View 3"); viewpoint identification "question", "option A picture" .. "option E picture"

Sample: sample_id = the item's folder relative to the data root with "/" replaced by "__" ("agiworld__robotic_action_planning__QA001";
unique by construction; flattened so the per-sample session directories and exports never nest -- the folder path itself is kept in
``rel_dir``, "agiworld/robotic_action_planning/QA001", and ``qa_dir`` holds the absolute folder); images = the listed files in the
listed order, resolved against the item's folder; question = one line per image "Image k: <illustration>" (the official per-image
caption, wording kept), a blank line, then the official question verbatim; ``choices`` = the options dict in letter order (both
entrypoints append it as "A. text" lines, so the question never lists the options -- for viewpoint identification the texts are the
official "Option A picture." captions and images 2-6 are those pictures); answer = the gold letter; question_type = subtask (folder
name); extra fields source, subtask, stratum (folder prefix, cross-checked against ``type``), illustrations, n_images, n_options.
``data_specific_prompt`` = "Select the single best option and answer with its letter."

Scoring (``evaluate_single`` / ``evaluate``): letter accuracy. The official parse (an ``Answer: X`` regex with a bare-letter
fallback) is replaced by the harness's letter extraction -- the same stages as embspatial.py restricted to A-E. The text is first
normalised (full-width punctuation, invisible characters) and stripped of TeX wrappers -- ``\\text{}`` / ``\\textbf{}`` / ``\\mathrm{}``
and friends anywhere, ``$..$`` / ``\\(..\\)`` around the whole snippet, nested ``\\boxed{}`` -- so "\\text{C}" (what the CoT entrypoint
hands over after stripping the box) and "\\boxed{\\text{C}}" (the agent's raw final answer) read identically. The chosen letter is then
extracted in this order: ``\\boxed{X}`` (the LAST box, brace-balanced; a trailing unterminated "\\boxed{X" -- the remnant the CoT
entrypoint's greedy strip leaves from a two-box reply such as "A} was my first guess, but on reflection \\boxed{C" -- is the final
snippet and counts as a boxed letter only when it carries one, otherwise the box is "boxed_no_letter" and only the option-text match
on its content remains; without any box, the text up to a stray unmatched "}" -- the remnant that strip leaves when prose after the
box holds a brace pair, "B}. Wait, the answer is C {x" -- is the box's content, so the prose after it is ignored on both arms; a
box's content is scored on its own) -> explicit answer markers ("the answer is X", "Answer: X", "correct
option (x)"; "the answer is C or D" is undecided) -> a bare / leading delimited letter ("C", "(C)", "C.", "C) ...", and an upper-case
letter followed by a line break, "(" or the end of the text: "C\\n\\nExplanation ...", "D (red line)"; a lower-case letter only with an
explicit delimiter; "(D) or (E)" stays undecided) -> weak markers ("option X") -> "(X)" / "X." / final-token letter -> else an exact,
case-insensitive match of the prediction (or its final line, the boxed content, or the text after the last answer marker) to one
option text. The undecided check ("A or B" joined only by connectors) is applied to the whole text when no answer-marker / leading
letter exists, and right after that letter otherwise. A letter outside the item's options, an undecided answer or any other text is
unparsed and scores 0 (counted in ``unparsed_predictions``). Metrics: overall_accuracy (item micro), overall_macro8 (unweighted mean
of the eight subtask accuracies -- the primary aggregate; the paper's "Avg." is undefined and matches neither macro
nor micro exactly, so both are reported), per_subtask, per_stratum (spatial vs robotic), per_source, per_source_subtask,
n_per_subtask, missing / unparsed counts, gold-letter priors (chance 1/5), detailed_results. Nothing here depends on which arm
produced the text.

Reference: https://huggingface.co/datasets/AaronFengZY24/MV_Robobench
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from spatial_agent.evals.base import BaseBenchmark, BaseBenchmarkSample
from spatial_agent.evals.scoring import get_prediction, write_json, write_results_summary

SOURCES = ["agiworld", "bridgev2"]
STRATA = ["spatial", "robotic"]
SUBTASKS = [   # folder names of the released snapshot; spatial stratum first, then robotic
    "spatial_cross_view_matching", "spatial_distance_judgement", "spatial_viewpoint_identification",
    "spatial_3d_spatial_consistency",
    "robotic_action_planning", "robotic_affordance_recognition", "robotic_step_execution", "robotic_trajectory_selection",
]
STRATUM_OF = {s: s.split("_", 1)[0] for s in SUBTASKS}
# Items per (source, subtask) in the released snapshot (HF tree 869ea1113cf2f08498e81f57ced72597238455c0): the expected
# counts of the loader's completeness check.
EXPECTED_COUNTS: Dict[Tuple[str, str], int] = OrderedDict([
    (("agiworld", "spatial_cross_view_matching"), 120), (("bridgev2", "spatial_cross_view_matching"), 80),
    (("agiworld", "spatial_distance_judgement"), 120), (("bridgev2", "spatial_distance_judgement"), 81),
    (("agiworld", "spatial_viewpoint_identification"), 256),
    (("agiworld", "spatial_3d_spatial_consistency"), 125), (("bridgev2", "spatial_3d_spatial_consistency"), 79),
    (("agiworld", "robotic_action_planning"), 124), (("bridgev2", "robotic_action_planning"), 80),
    (("agiworld", "robotic_affordance_recognition"), 128), (("bridgev2", "robotic_affordance_recognition"), 81),
    (("agiworld", "robotic_step_execution"), 154), (("bridgev2", "robotic_step_execution"), 80),
    (("agiworld", "robotic_trajectory_selection"), 120), (("bridgev2", "robotic_trajectory_selection"), 80),
])
EXPECTED_N = sum(EXPECTED_COUNTS.values())   # 1,708
QA_FILE = "QA.json"
ID_SEP = "__"   # sample_id = rel_dir with "/" -> ID_SEP ("agiworld__robotic_action_planning__QA001"); no folder name contains it

_LETTERS = "ABCDE"
_LC = "[A-E]"
_LCI = "[A-Ea-e]"

# Full-width / typographic punctuation and invisible characters -> ASCII, so "（C）", "Answer：C" or "C\u200b" parse.
_PUNCT_NORMALISE = str.maketrans({
    "（": "(", "）": ")", "：": ":", "．": ".", "，": ",", "－": "-", "–": "-", "—": "-",
    "“": '"', "”": '"', "‘": "'", "’": "'", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00a0": " ",
})
_STRONG_MARKERS = (r"final\s+answer|correct\s+answer|best\s+answer|the\s+answer|answer\s+is|best\s+option|"
                   r"correct\s+option|best\s+choice|correct\s+choice|answer")
_WEAK_MARKERS = r"option|choice"


def _marker_pattern(words: str) -> "re.Pattern[str]":
    """<marker>[ is| would be| should be][: | - | =] then "(x)", an upper-case X not glued to a word, or a lower-case x
    only as the final token (so "answer is a line" never yields A while "answer is a" / "answer: b." do)."""
    return re.compile(
        r"(?i:" + words + r")\b\s*(?i:is|would\s+be|should\s+be)?\s*[:\-=]?\s*"
        r"(?:\(\s*(" + _LCI + r")\s*\)|(" + _LC + r")(?![A-Za-z0-9])|(" + _LCI + r")(?=[\s\.\!\)\,]*$))"
    )


_STRONG_RE = _marker_pattern(_STRONG_MARKERS)
_WEAK_RE = _marker_pattern(_WEAK_MARKERS)
_AFTER_MARKER_RE = re.compile(r"(?:answer|option|choice)\s*(?:is|:|=)?\s*", re.IGNORECASE)
# Two letters joined only by connectors ("A or B", "(A) / (B)", "C, D", "either A or B"): an undecided answer.
_UNDECIDED_RE = re.compile(
    r"(?<![A-Za-z0-9])\(?(" + _LC + r")\)?\s*(?:,\s*|/\s*|\b(?:or|and|nor|vs\.?|versus)\b\s*)+\(?(" + _LC + r")\)?(?![A-Za-z0-9])")
_STANDALONE_RE = re.compile(r"(?<![A-Za-z0-9])" + _LC + r"(?![A-Za-z0-9])")
# A leading option letter: any case with an explicit delimiter ("C. Pink line", "(c) ..", "C) ..", "C, ..", "C}"), or an
# upper-case letter followed by a line break, an opening parenthesis or the end of the text ("C\n\nExplanation: ..",
# "D (red line)", "C"). A lower-case letter without a delimiter ("a line is visible") is never a leading letter.
_LEADING_RE = re.compile(
    r"\(?\s*(" + _LCI + r")\s*[\)\.\:\-\,\;\}](?![A-Za-z0-9])"
    r"|(" + _LC + r")(?:[ \t]*(?:\n|\()|\s*\Z)")
# TeX text wrappers (content without braces; applied repeatedly, so nested wrappers unwrap inside-out), math delimiters
# around a whole snippet, and the opening of a \boxed{} (closed by brace counting, so any nesting depth works).
_TEX_WRAP_RE = re.compile(
    r"\\(?:text|textbf|textit|textrm|texttt|textsf|mathrm|mathbf|mathit|mathsf|mathtt|operatorname)\s*\{([^{}]*)\}")
_MATH_DELIM_RE = re.compile(r"\A(?:\$\$(.*?)\$\$|\$([^$]*)\$|\\\((.*?)\\\)|\\\[(.*?)\\\])\Z", re.DOTALL)
_BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")


def _undecided(s: str) -> bool:
    """True when the text's last standalone letters are two different options joined only by connectors."""
    ms = list(_UNDECIDED_RE.finditer(s))
    if not ms or ms[-1].group(1) == ms[-1].group(2):
        return False
    return not _STANDALONE_RE.search(s[ms[-1].end():])


def _undecided_at(s: str, start: int) -> bool:
    """True when the option letter at index ``start`` opens an undecided pair ("C or D", "(D) or (E)", "C, D"): the check
    applied right after an answer marker or to a leading letter, so "the answer is C or D" is undecided while "the answer
    is C. A or B were close" keeps C."""
    m = _UNDECIDED_RE.match(s, start)
    return bool(m) and m.group(1) != m.group(2)


def _norm_text(s: str) -> str:
    """Normalise free text for the option-text comparison (case, quotes, markdown, brackets, trailing period)."""
    s = str(s).translate(_PUNCT_NORMALISE).strip().lower()
    s = re.sub(r"[\*`\"']", "", s)
    s = s.strip().strip("()[]").strip().rstrip(".").strip()
    return re.sub(r"\s+", " ", s)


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
    ``\\boxed{..}`` that IS the whole snippet (nested boxes). "\\text{C}" -> "C"; "\\boxed{\\text{Pink line.}}" -> "Pink line."."""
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
    "boxed_fragment" (content of a trailing unterminated ``\\boxed{``, which wins over any earlier complete box) or "plain"
    (no box: the whole text). Text without any box that holds a stray unmatched "}" -- the remnant the CoT entrypoint's greedy
    strip leaves when prose after the box holds a brace pair: "\\boxed{B}. Wait, the answer is C {x}" -> "B}. Wait, the answer
    is C {x" -- is cut at that brace (brace-balanced from the start, so "\\text{Square}}. Not Manhattan {x" keeps "Square"
    whole) and the part before it is the box's content (kind "boxed"), so the prose after it is ignored exactly as the agent
    path ignores prose after its box. Punctuation is normalised and TeX wrappers removed first, so "\\text{C}" (CoT path, box
    already stripped by the entrypoint) and "\\boxed{\\text{C}}" (agent path, raw) both yield "C"."""
    s = _unwrap_tex(str(prediction or "").translate(_PUNCT_NORMALISE), peel_boxed=False)
    spans = _boxed_spans(s)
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


def _letter_from_plain(text: str) -> Tuple[str, str]:
    """Letter A-E from text without a ``\\boxed{}`` -> (letter, rule); ("", "") if none. Lower-case letters count only in
    unambiguous positions (bare letter, "(c)", leading "c." / "c)", final token after an answer marker). The undecided
    check ("A or B" joined only by connectors) yields ("", "undecided"); it is applied right after the last answer-marker
    letter when a marker exists ("the answer is C or D"), at a leading letter ("(D) or (E)") and otherwise to the whole text."""
    s = re.sub(r"[\*_`\"']+", " ", text).strip()        # markdown emphasis / quotes
    if not s:
        return "", ""
    m = re.fullmatch(r"\(?\s*(" + _LCI + r")\s*[\)\.\:\!\,\}]?", s)                      # "C", "(C)", "C.", "c"
    if m:
        return m.group(1).upper(), "bare_letter"
    ms = list(_STRONG_RE.finditer(s))                                                      # "the answer is C" (last)
    if ms:
        gi = next(i for i in (1, 2, 3) if ms[-1].group(i))
        if _undecided_at(s, ms[-1].start(gi)):                                             # "the answer is C or D"
            return "", "undecided"
        return ms[-1].group(gi).upper(), "answer_marker"
    m = _LEADING_RE.match(s)                                       # "C. Pink line", "(c) ..", "C) ..", "C\n\n..", "D (red line)"
    if m:
        gi = 1 if m.group(1) else 2
        if _undecided_at(s, m.start(gi)):                                                  # "(D) or (E)", "C, D"
            return "", "undecided"
        return m.group(gi).upper(), "leading_letter"
    if _undecided(s):                                                                      # "A or B" / "either A or B" -> no answer
        return "", "undecided"
    ms = list(_WEAK_RE.finditer(s))                                                        # "option C" (last)
    if ms:
        return next(g for g in ms[-1].groups() if g).upper(), "option_marker"
    found = re.findall(r"\((" + _LC + r")\)", s)                                           # "... is (C)." (last)
    if found:
        return found[-1].upper(), "parenthesised"
    found = re.findall(r"(?<![A-Za-z0-9])(" + _LC + r")[\.\:](?![A-Za-z0-9])", s)          # "... C." (last)
    if found:
        return found[-1].upper(), "letter_period"
    m = re.search(r"(?<![A-Za-z0-9])(" + _LC + r")[\.\)\!\,]?\s*$", s)                      # "I think it is C"
    if m:
        return m.group(1).upper(), "final_token"
    clean = re.sub(r"[^A-Za-z]", "", s)
    if len(clean) == 1 and clean.upper() in _LETTERS:
        return clean.upper(), "single_letter_char"
    return "", ""


def extract_letter(prediction: str) -> Tuple[str, str]:
    """Option letter A-E from a model output -> (letter, rule). TeX wrappers are removed first ("\\text{C}" == "C"). A
    ``\\boxed{}`` answer is final: only the content of the last box (or of a trailing unterminated "\\boxed{X" fragment) is
    inspected (rule prefixed "boxed:" / "boxed_fragment:"), and a box without a letter yields ("", "boxed_no_letter")."""
    if not prediction:
        return "", ""
    snippet, kind = _final_snippet(prediction)
    if kind == "plain":
        return _letter_from_plain(snippet) if snippet else ("", "")
    letter, rule = _letter_from_plain(snippet)
    prefix = "boxed:" if kind == "boxed" else "boxed_fragment:"
    return (letter, prefix + rule) if letter else ("", "boxed_no_letter")


def resolve_choice(prediction: str, choices: Mapping[str, str]) -> Tuple[str, str]:
    """Letter extraction restricted to the item's option letters, then an exact (normalised) option-text match on the whole
    text, its final line, the boxed content or the text after the last answer marker (TeX wrappers removed, so the boxed
    "\\text{Pink line.}" resolves) -> (letter, rule); ("", "unparsed") if nothing is unambiguous (a text shared by two options
    of the item included), ("", "letter_not_an_option") when the extracted letter is not one of the item's options."""
    valid = [L for L in _LETTERS if L in {str(k).strip().upper() for k in (choices or {})}]
    letter, rule = extract_letter(prediction)
    if letter:
        return (letter, rule) if (letter in valid or not valid) else ("", "letter_not_an_option")
    if not prediction or not choices:
        return "", "unparsed"
    base, _kind = _final_snippet(prediction)
    lines = [ln for ln in base.splitlines() if ln.strip()]
    cands = [base] + ([lines[-1]] if lines else [])
    ms = list(_AFTER_MARKER_RE.finditer(base))
    if ms:
        cands.append(base[ms[-1].end():])
    norm_choices = {str(L).strip().upper(): _norm_text(t) for L, t in choices.items()}
    for cand in cands:
        n = _norm_text(cand)
        if not n:
            continue
        hits = [L for L, t in norm_choices.items() if t and t == n]
        if len(hits) == 1:
            return hits[0], "option_text"
    return "", "unparsed"


@dataclass
class MVRoboBenchSample(BaseBenchmarkSample):
    """One MV-RoboBench item. ``choices`` (letter -> option text, letter order) is appended as "A. text" lines by both
    entrypoints, so the question text itself never lists the options."""

    choices: Dict[str, str] = field(default_factory=dict)
    source: str = ""                                          # agiworld | bridgev2
    subtask: str = ""                                         # folder name, e.g. spatial_cross_view_matching (== question_type)
    stratum: str = ""                                         # spatial | robotic (folder prefix == QA.json "type")
    illustrations: List[str] = field(default_factory=list)    # official per-image captions, image order
    n_images: int = 0
    n_options: int = 0
    rel_dir: str = ""                                         # item folder relative to the data root, "/" separated
    qa_dir: str = ""                                          # absolute path of the item's folder


class MVRoboBench(BaseBenchmark):
    """MV-RoboBench loader and letter-accuracy scorer."""

    data_specific_prompt = "Select the single best option and answer with its letter."

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None):
        self.found_counts: Dict[Tuple[str, str], int] = OrderedDict()   # (source, subtask) -> items on disk (before the filter)
        self.anomalies: List[str] = []                                    # per-item structural oddities that do not stop the load
        self.snapshot_complete: bool = False
        super().__init__(data_path, question_type)

    # ── loading ──────────────────────────────────────────────────────────

    @staticmethod
    def rel_dir_of(rel_path: str) -> str:
        """The item's folder relative to the data root, forward slashes ("agiworld/robotic_action_planning/QA001")."""
        return rel_path.replace(os.sep, "/").strip("/")

    @staticmethod
    def sample_id_of(rel_dir: str) -> str:
        """Sample id = the relative folder flattened: "/" -> "__" ("agiworld__robotic_action_planning__QA001")."""
        return MVRoboBench.rel_dir_of(rel_dir).replace("/", ID_SEP)

    @staticmethod
    def rel_dir_from_sample_id(sample_id: str) -> str:
        """Inverse of ``sample_id_of`` ("agiworld__robotic_action_planning__QA001" -> "agiworld/robotic_action_planning/QA001")."""
        return str(sample_id).replace(ID_SEP, "/")

    def _wants(self, source: str, subtask: str, stratum: str) -> bool:
        """question_type filter: subtask (with or without its stratum prefix), stratum or source, case-insensitively."""
        if not self.question_type_filter:
            return True
        wanted = {str(q).strip().lower() for q in self.question_type_filter}
        short = subtask.split("_", 1)[1] if "_" in subtask else subtask
        return bool({source.lower(), subtask.lower(), short.lower(), stratum.lower()} & wanted)

    def _item_files(self) -> List[str]:
        """Sorted QA.json paths "<root>/<source>/<subtask>/QA###/QA.json" (glob skips the hidden HF .cache tree)."""
        return sorted(glob.glob(os.path.join(glob.escape(self.data_path), "*", "*", "*", QA_FILE)))

    @staticmethod
    def _load_json(path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _parse_item(self, qa_path: str) -> Tuple[MVRoboBenchSample, List[str]]:
        """QA.json -> (sample, missing image paths). Raises ValueError on a structural defect of the item."""
        qa_dir = os.path.dirname(qa_path)
        rel_dir = self.rel_dir_of(os.path.relpath(qa_dir, self.data_path))
        parts = rel_dir.split("/")
        if len(parts) != 3:
            raise ValueError(f"MV-RoboBench: unexpected item location {rel_dir!r} (expected <source>/<subtask>/QA###)")
        source, subtask, item_dir = parts
        if source not in SOURCES:
            raise ValueError(f"MV-RoboBench: unknown source folder {source!r} ({rel_dir})")
        if subtask not in SUBTASKS:
            raise ValueError(f"MV-RoboBench: unknown subtask folder {subtask!r} ({rel_dir}); known: {SUBTASKS}")
        if ID_SEP in item_dir:
            raise ValueError(f"MV-RoboBench: item folder {rel_dir!r} contains the id separator {ID_SEP!r}")
        stratum = STRATUM_OF[subtask]
        sid = self.sample_id_of(rel_dir)

        row = self._load_json(qa_path)
        for key in ("images", "question", "options", "correct", "type"):
            if key not in row:
                raise ValueError(f"MV-RoboBench: {rel_dir} lacks the field {key!r}")
        declared = str(row["type"]).strip().lower()
        if declared != stratum:
            raise ValueError(f"MV-RoboBench: {rel_dir} declares type {declared!r} but lives in the {stratum!r} folder")

        options = row["options"]
        if not isinstance(options, dict) or len(options) < 2:
            raise ValueError(f"MV-RoboBench: {rel_dir} has malformed options {options!r}")
        letters = sorted(str(k).strip().upper() for k in options)
        if letters != list(_LETTERS[: len(letters)]):
            raise ValueError(f"MV-RoboBench: {rel_dir} option letters {letters} are not a prefix of A-E")
        choices: Dict[str, str] = OrderedDict()
        for L in _LETTERS[: len(letters)]:
            key = next(k for k in options if str(k).strip().upper() == L)
            choices[L] = str(options[key]).strip()
        gold = str(row["correct"]).strip().upper()
        if gold not in choices:
            raise ValueError(f"MV-RoboBench: {rel_dir} gold {row['correct']!r} is not one of its options {list(choices)}")

        images_meta = row["images"]
        if not isinstance(images_meta, list) or not images_meta:
            raise ValueError(f"MV-RoboBench: {rel_dir} has no images")
        images: List[str] = []
        illustrations: List[str] = []
        missing: List[str] = []
        for im in images_meta:
            if not isinstance(im, dict) or "path" not in im:
                raise ValueError(f"MV-RoboBench: {rel_dir} has a malformed image entry {im!r}")
            path = os.path.normpath(os.path.join(qa_dir, str(im["path"]).strip()))
            if not os.path.isfile(path):
                missing.append(path)
            images.append(path)
            illustrations.append(str(im.get("illustration", "")).strip())
        if any(not ill for ill in illustrations):
            self.anomalies.append(f"{rel_dir}: an image has an empty illustration caption")
        if subtask == "spatial_viewpoint_identification" and len(images) != 1 + len(choices):
            self.anomalies.append(f"{rel_dir}: viewpoint identification with {len(images)} images for {len(choices)} options")

        official_question = str(row["question"]).strip()
        if not official_question:
            raise ValueError(f"MV-RoboBench: {rel_dir} has an empty question")
        header = "\n".join(f"Image {k}: {ill}" for k, ill in enumerate(illustrations, 1))
        question = f"{header}\n\n{official_question}"

        sample = MVRoboBenchSample(
            sample_id=sid,
            question=question,
            question_type=subtask,
            images=images,
            answer=gold,
            choices=choices,
            source=source,
            subtask=subtask,
            stratum=stratum,
            illustrations=illustrations,
            n_images=len(images),
            n_options=len(choices),
            rel_dir=rel_dir,
            qa_dir=qa_dir,
        )
        return sample, missing

    def read_data(self) -> None:
        self.data_path = os.path.abspath(self.data_path)
        files = self._item_files()
        if not files:
            raise FileNotFoundError(
                f"MV-RoboBench data not found under {self.data_path} (expected <source>/<subtask>/QA###/{QA_FILE}). "
                f"Download the HF dataset AaronFengZY24/MV_Robobench into {self.data_path}/")
        seen = set()
        missing_images: List[str] = []
        for key in EXPECTED_COUNTS:
            self.found_counts[key] = 0
        for qa_path in files:
            sample, missing = self._parse_item(qa_path)
            if sample.sample_id in seen:
                raise ValueError(f"MV-RoboBench: duplicate sample_id {sample.sample_id!r}")
            seen.add(sample.sample_id)
            self.found_counts[(sample.source, sample.subtask)] = self.found_counts.get((sample.source, sample.subtask), 0) + 1
            missing_images.extend(missing)
            if not self._wants(sample.source, sample.subtask, sample.stratum):
                continue
            self.data.append(sample)

        n_found = len(seen)
        self.snapshot_complete = (n_found == EXPECTED_N and not missing_images
                                  and all(self.found_counts.get(k, 0) == v for k, v in EXPECTED_COUNTS.items()))
        if n_found != EXPECTED_N or any(self.found_counts.get(k, 0) != v for k, v in EXPECTED_COUNTS.items()):
            deficits = {f"{s}/{t}": f"{self.found_counts.get((s, t), 0)}/{v}" for (s, t), v in EXPECTED_COUNTS.items()
                        if self.found_counts.get((s, t), 0) != v}
            print(f"[MVRoboBench] WARNING: {n_found} items on disk, the released snapshot has {EXPECTED_N}; "
                  f"found/expected per cell: {deficits}")
        if missing_images:
            raise FileNotFoundError(
                f"MV-RoboBench: {len(missing_images)} image files referenced by {QA_FILE} are missing under {self.data_path} "
                f"(first: {missing_images[:5]}); the snapshot is incomplete or damaged")
        if self.anomalies:
            print(f"[MVRoboBench] {len(self.anomalies)} item anomalies (first: {self.anomalies[:3]})")
        print(f"[MVRoboBench] Loaded {len(self.data)} samples ({n_found} items on disk) from {self.data_path}")

    # ── scoring ──────────────────────────────────────────────────────────

    def extract_answer(self, prediction: str) -> str:
        """Return the predicted option letter (A-E) or "" if unparsable (the option-text fallback needs the sample)."""
        return extract_letter(prediction)[0]

    def score_item(self, sample: MVRoboBenchSample, prediction: str) -> Dict[str, Any]:
        letter, rule = resolve_choice(prediction or "", dict(getattr(sample, "choices", {}) or {}))
        gold = str(sample.answer).strip().upper()
        ok = bool(letter) and letter == gold
        return {"gold": gold, "parsed": letter, "parsed_rule": rule, "correct": ok, "score": 1.0 if ok else 0.0}

    def evaluate_single(self, sample: BaseBenchmarkSample, prediction: str) -> Optional[float]:
        return self.score_item(sample, prediction)["score"]

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        """Item (micro) accuracy over self.data, the 8-subtask unweighted macro (the primary aggregate), and
        stratum / source / cell tables."""
        per_subtask: Dict[str, Dict[str, int]] = {}
        per_stratum: Dict[str, Dict[str, int]] = {}
        per_source: Dict[str, Dict[str, int]] = {}
        per_cell: Dict[str, Dict[str, int]] = {}
        detailed: List[Dict[str, Any]] = []
        missing = unparsed = 0
        gold_counts: Dict[str, int] = {}
        gold_counts_subtask: Dict[str, Dict[str, int]] = {}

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
            gc = gold_counts_subtask.setdefault(s.subtask, {})
            gc[r["gold"]] = gc.get(r["gold"], 0) + 1
            _bump(per_subtask, s.subtask, r["correct"])
            _bump(per_stratum, s.stratum, r["correct"])
            _bump(per_source, s.source, r["correct"])
            _bump(per_cell, f"{s.source}/{s.subtask}", r["correct"])
            detailed.append({
                "sample_id": s.sample_id, "rel_dir": s.rel_dir, "source": s.source, "subtask": s.subtask, "stratum": s.stratum,
                "n_images": s.n_images, "n_options": s.n_options, "gold": r["gold"],
                "gold_text": s.choices.get(r["gold"], "") if s.choices else "",
                "parsed": r["parsed"], "parsed_rule": r["parsed_rule"], "correct": r["correct"], "score": r["score"],
                "prediction": raw,
            })

        def _table(stats: Dict[str, Dict[str, int]], order: List[str]) -> Dict[str, Dict[str, Any]]:
            keys = [k for k in order if k in stats] + sorted(set(stats) - set(order))
            return {k: {"accuracy": stats[k]["correct"] / max(stats[k]["total"], 1),
                        "correct": stats[k]["correct"], "total": stats[k]["total"]} for k in keys}

        total = len(detailed)
        correct = sum(int(d["correct"]) for d in detailed)
        subtask_table = _table(per_subtask, SUBTASKS)
        for k in subtask_table:
            subtask_table[k]["stratum"] = STRATUM_OF.get(k, "")
        macro_vals = [subtask_table[k]["accuracy"] for k in SUBTASKS if k in subtask_table]
        best_letter = max(gold_counts, key=gold_counts.get) if gold_counts else ""
        cell_order = [f"{s}/{t}" for (s, t) in EXPECTED_COUNTS]
        results: Dict[str, Any] = {
            "total_samples": total,
            "correct_samples": correct,
            "overall_accuracy": correct / max(total, 1),
            "overall_macro8": (sum(macro_vals) / len(macro_vals)) if macro_vals else 0.0,
            "macro_n_subtasks": len(macro_vals),      # 8 when the whole benchmark is loaded
            "primary_metric": "overall_macro8",
            "overall_aggregation": ("overall_macro8 = primary aggregate (unweighted mean of the 8 subtask accuracies); "
                                    "overall_accuracy = micro letter accuracy over loaded items; the paper's Avg. is undefined and "
                                    "matches neither macro nor micro exactly, so both are reported; strata / sources are plain means"),
            "n_items": total,
            "missing_predictions": missing,       # ids absent from the prediction dict (scored 0, also counted as unparsed)
            "unparsed_predictions": unparsed,     # predictions (incl. empty / missing) that yield no option letter
            "chance_accuracy": 1.0 / len(_LETTERS),
            "gold_letter_prior": {
                "counts": {k: gold_counts[k] for k in sorted(gold_counts)},
                "best_constant_letter": best_letter,
                "best_constant_accuracy": (gold_counts[best_letter] / total) if total else 0.0,
                "per_subtask": {k: {L: gold_counts_subtask[k][L] for L in sorted(gold_counts_subtask[k])}
                                for k in SUBTASKS if k in gold_counts_subtask},
            },
            "per_subtask": subtask_table,
            "n_per_subtask": {k: v["total"] for k, v in subtask_table.items()},
            "per_stratum": _table(per_stratum, STRATA),
            "per_source": _table(per_source, SOURCES),
            "per_source_subtask": _table(per_cell, cell_order),
            "detailed_results": detailed,
        }
        if output_dir:
            write_results_summary(output_dir, results)
            write_json(os.path.join(output_dir, "results_details.json"), detailed)
        self.pretty_print_results(results)
        return results

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        print(f"\n{'=' * 70}")
        print("MV-RoboBench Results")
        print(f"{'=' * 70}")
        print(f"Items: {results['total_samples']}  Correct: {results['correct_samples']}  "
              f"Macro-8 (primary): {results['overall_macro8'] * 100:.2f}% ({results['macro_n_subtasks']} subtasks)  "
              f"Micro: {results['overall_accuracy'] * 100:.2f}%  (chance 20.0%, majority-letter "
              f"{results['gold_letter_prior']['best_constant_accuracy'] * 100:.1f}%, "
              f"unparsed {results['unparsed_predictions']}, missing {results['missing_predictions']})")
        for title, key in (("Subtask", "per_subtask"), ("Stratum", "per_stratum"), ("Source", "per_source")):
            table = results.get(key, {})
            if not table:
                continue
            print(f"\n{title:<36s} {'Acc':>8s} {'Correct':>8s} {'Total':>6s}")
            print(f"{'-' * 36} {'-' * 8} {'-' * 8} {'-' * 6}")
            for name, st in table.items():
                print(f"{name:<36s} {st['accuracy'] * 100:>7.2f}% {st['correct']:>8d} {st['total']:>6d}")
        print(f"{'=' * 70}\n")
