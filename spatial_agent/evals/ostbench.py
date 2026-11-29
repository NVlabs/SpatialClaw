"""OST-Bench (Lin et al., NeurIPS 2025; arXiv 2507.07984) -- data loader, single-turn rendering, turn-aware 32-frame policy and
the official per-question scorer.

OST-Bench (Online Spatio-Temporal scene understanding) follows an agent that explores a room: a scene is a dialogue of 1-10
turns, every turn adds 4 or 5 new images (the count is fixed per scene) and at most one question that must be answered from
everything observed so far, for the agent's state at the end (last image) of that turn.

Data layout (``data/OST-Bench/``, HF ``rbler/OST-Bench``, CC BY-NC 4.0; evaluation split only):
    OST_bench.json                    10,165 rows = turns, grouped by scene and ordered by turn: scan_id, turn_id (1..T, no gaps),
                                      type, new_observations (4 or 5 relative image paths), origin_question, option (list of
                                      option texts, [] for numeric questions), answer (option text / number as text),
                                      system_prompt (one template; states the scene's number of turns and images per turn),
                                      user_message (the official pre-formatted prompt of the turn)
    image_upload/<scan_id>/<file>     the unpacked img.zip: 1,386 scene folders, 44,936 referenced images, every one used once
    9,528 rows carry a question; 637 rows have type "None" ("There is no question for this turn.": images only, never scored);
    1,386 scenes, 1,385 with at least one question (1mp3d_0030_region5 has none).
    source (from the scan id)   scenes   questions   native frame size (width x height)
      scannet       scene####_##          555     4,028     1296 x 968 (540 scenes), 640 x 480 (15 scenes)
      matterport3d  #mp3d_####_region#    282     1,445     1280 x 1024
      arkitscenes   Validation_########   549     4,055     256 x 192 and 192 x 256 (175 scenes mix both orientations)

Question types (the official ``type`` string = ``question_type``; 20 leaf types, n over the whole benchmark):
    Agent_state           orientation(Judgement) 477 · position(Judgement) 271 · orientation(Estimation) 455 · position(Estimation) 351
    Agent_visible_info    existence(Judgement) 1,299 · order(Judgement) 440 · diversity(Judgement) 267 · existence(Temporal-loc1) 539 ·
                          existence(Temporal-loc2) 482 · quantity(Counting) 315
    Agent_object_spatial  direction(Judgement1 / 2 / 3) 450 / 668 / 407 · distance(Judgement1 / 2 / 3) 695 / 242 / 341 ·
                          direction(Estimation) 393 · distance(Estimation) 552 · direction(Temporal-loc) 407 · distance(Temporal-loc) 477
    answer kind: option (Judgement: 2-4 option texts, the gold is one of them) 5,557 · numeric (Estimation: metres or degrees,
    two decimals, all > 0) 1,751 · count (Counting: an integer >= 0; Temporal-loc: a turn index >= 1) 2,220.

Single-turn rendering (DECLARED DEVIATION from the official multi-round protocol). Three of the four official baseline scripts
feed a scene as one dialogue -- the system prompt, then per turn the turn's new images and its ``user_message`` -- and keep every
earlier turn in the context: its images, its question and the model's own reply (models/QwenVL_baseline.py, InternVL_baseline.py,
proprietary_baseline.py; turns without a question are sent and answered too). The fourth, models/LLaVA_baseline.py, is
single-turn: one message per question with a preamble, one line per earlier turn carrying that turn's images, and the current
``user_message`` whose JSON sentence is replaced by "Only give me your answer!" -- no earlier question, no reply. This harness is
single-turn as well, so one sample = one scored question, with
    images    every image observed up to and including the question's turn, in order; when more than 32 are available, exactly
              32 chosen turn by turn (``turn_frame_positions``): the question's turn keeps ALL its c images (the official
              message says "these are the c images you took"), the other 32 - c slots are divided over the t - 1 earlier turns
              -- (32 - c) // (t - 1) each, one more for the latest (32 - c) % (t - 1) of them -- and a turn that keeps q of its
              c images keeps the positions round(i * (c - 1) / (q - 1)), i = 0..q-1, so EVERY turn keeps its first and its last
              image (the agent's state at the end of a turn is what the questions refer to). Kept per turn: 7 turns of 5 ->
              4,4,4,5,5,5,5; 8 x 5 -> 3,4,4,4,4,4,4,5; 9 x 5 -> 3,3,3,3,3,4,4,4,5; 10 x 5 -> 3 (nine times),5; 9 x 4 ->
              3,3,3,3,4,4,4,4,4 (the only layouts with more than 32 images). The choice is made here, in the loader, so both
              entrypoints receive the same list and keep every returned frame (``run.py``: all frames when there are <= 32;
              ``cot_baseline.py`` likewise); native size, no resizing here;
    question  the official ``system_prompt`` verbatim; a layout block that says which of the provided images, numbered from 1,
              belong to which turn ("Turn 2: images 6-10"; for a turn shown in part also which of its images are shown, "Turn
              1: images 1-3 (the 1st, 3rd and 5th of its 5 images)") -- in the official dialogue the turn boundaries are given
              by the message structure, and 47 % of the questions name a turn or ask for a turn index; then the official
              ``user_message`` of the question's turn verbatim, minus its last sentence "Give me your answer and your reason in
              a JSON format({answer:.., reason:str})", which is replaced by ``data_specific_prompt``.
    NOT included: the earlier questions of the scene and the model's replies to them. No question text refers to an earlier
    question or answer; the questions refer to earlier TURNS (their images and the agent's pose at their end).
The options stay inside the question text exactly as the official prompt lists them ("Please choose the answer from ['Yes',
'No']"); the sample has no ``choices`` attribute, so the entrypoints append no lettered lines, and the answer is the option text.
``data_specific_prompt`` = "Answer with the exact text of the option you choose, or with a single number when a numerical value
is requested." (the baseline arm must use the format-agnostic ``cot_fmt`` system prompt).

Sample: sample_id = "<scan_id>_t<turn:02d>" (unique: one question per turn; letters, digits and "_" only); answer = the gold
text; question_type = the official type; extra fields scene (= scan_id, the cluster key), source, turn_id, category,
sub_category, question_format, subtype (the official merged type, e.g. direction(Judgement) for Judgement1-3), answer_kind,
options, answer_index, n_frames_seen / n_frames / subsampled / frames_bucket / frame_positions / frame_turns, ref_turn (the
turn a question names, "at the end of turn 3"), turn_ends_dropped / ref_turn_end_dropped (turns whose last image is not
provided / the named turn is one of them: empty and False on every sample under the turn-aware rule, and the loader raises
otherwise), native frame sizes (``frame_sizes`` / ``native_size``), ``lowres`` (native short edge < 480 px) and
``mixed_orientation`` (the provided images mix portrait and landscape frames); the three size fields are read lazily from the
image headers and cached.

Scoring -- a port of evaluation/OST_evaluator.py (commit d393d39, sha256 ddaba7c2...a48f), applied to the answer text that the
harness extracts identically for both arms:
    answer text   NFKC / punctuation normalisation and TeX unwrapping (``\\text{}``, ``$..$``, nested ``\\boxed{}``); the content of
                  the LAST non-empty ``\\boxed{}`` when there is one (brace-balanced; the remnants that
                  cot_baseline._extract_boxed's greedy strip leaves -- a trailing unterminated "\\boxed{X" after an unmatched
                  "}", or text cut at a stray "}" -- resolve to the same box), else the whole text; a reply whose only boxes
                  are empty has no answer on either path. Before these rules the text is reduced exactly as the no-tool
                  entrypoint's extraction would reduce it (the text between the first "\\boxed{" and the last "}", applied
                  repeatedly), so a raw final answer and its extracted form are read as ONE string -- by construction for
                  every reply without a "}" that closes nothing, cut anywhere or not (``final_snippet``). Then the official
                  ``process_answer`` field extraction when the text
                  carries an ``"answer":`` / ``answer:`` key ({"answer": .., "reason": ..}) -- an apostrophe inside a word is
                  kept there, so a contraction in the value stays one ("isn't"; the official function turns every apostrophe
                  into a double quote); wrapping quotes, brackets, markdown
                  emphasis and a final period are removed. When the text holds an explicit answer marker followed by a
                  connector ("the answer is ..", "Answer: ..", "final answer = ..") only the part after the last marker is
                  read; a marker without a connector ("X is the correct answer because ..") is ordinary text, a hyphen
                  glued to a digit is a minus sign and not a connector ("The answer is -90" answers -90), and a marker phrase
                  alone on its line ("Final answer", line break, "2.4 m") is a marker whose answer is the next line. The
                  tolerant rules below (an option named inside a sentence, the LCS fallback, a number with words around it)
                  read ONE answer line of at most 300 characters: the answer when it is a single line, or the first line
                  after a marker. A multi-line reply without a box, an answer key or a marker -- a reasoning passage -- is
                  parsed only when one of its lines IS an option or a bare number, or when its first or last line is an
                  option letter, so a truncated reasoning text earns no credit for mentioning an option or a number.
    Judgement     the official rule picks the option with the longest common subsequence (LCS, case-insensitive) with the answer
                  and scores 1 when it is the gold option. Port with declared guards: (1) an answer that equals one option up to
                  case, spacing, hyphenation, punctuation and articles (the whole text, or exactly one of its lines), or whose comma /
                  "and"-separated parts are those of exactly one option in another order, is that option -- the official LCS
                  argmax assigns the gold text itself to an earlier-listed option on 11 of the 5,557 Judgement items; (2) an
                  option letter within the number of options selects the option at that position of the official list (rule
                  "option_letter") in three forms: the answer IS a lone letter ("B", "b", "(B)", "[B]", "B."); the answer IS
                  the phrase "option B" / "choice B" / "answer B" ("the" / "my" and "final" / "correct" / "best" may precede
                  the noun; "is", a colon, a hyphen or an equals sign may follow it; the letter may stand in brackets or
                  quotes); or the first or the last line of a multi-line answer is one of these two ("B", blank line,
                  "Because .."). Different letters on different lines or side by side ("A or B") are undecided. The
                  questions show no letters, but a system prompt may ask for "the option letter", so leaving letters
                  unparsed would penalise an arm for its prompt; the row flag ``lone_letter`` (True for every letter form)
                  and ``score_letters_unparsed`` give the reading without this rule; (3) an answer
                  that names exactly one option (its words in order, as whole words) is that option, unless the name is
                  directly preceded by a negator or an opposing prefix as a separate word (not, n't, no, never, non, anti,
                  counter: "not farther", "anti clockwise"), which is undecided; one that names two or more different options
                  is undecided and unparsed; (4) otherwise the official LCS argmax decides, but only on the answer line, only
                  when the LCS covers at least 60 % of the answer and at least 60 % of the chosen option, only when that option
                  is the single longest match (np.argmax would take the first of several), only for an option of at least 6
                  characters ("now" is not "No", "light" is not "right") and only when the line holds no negator (not, no,
                  never, non, cannot, a word ending in n't; also glued by a hyphen) that is not a word of the chosen option
                  ("not counter-clockwise", "no further": undecided) -- so a reasoning passage, a refusal, an unrelated
                  string, a fragment of an option, a negated near-miss or an answer equally close to two options is unparsed
                  instead of being credited to whichever option shares most letters with it or happens to be listed first.
                  In an answer the Unicode hyphens and dashes U+2010-U+2015 are hyphens for all of these rules (written
                  with a non-breaking hyphen, "counter-clockwise" does not name "clockwise" either).
    Estimation    Mean Relative Accuracy exactly as the official code: 0.1 * #{c in 0.50, 0.55, .., 0.95 : |gt - pred| / |gt| < 1 - c}
                  (strict "<", the official float arithmetic). The official code accepts only text that ``float()`` parses; here
                  that is tried first and otherwise the number is read tolerantly: view / turn references and percentages are
                  deleted, "±" keeps the central value, a range is a hedge and never a value -- it is deleted, next to
                  a deleted range only a value that carries a unit is read ("2.4 m (range 2-3 m)"), and an answer that names
                  nothing else or only numbers without a unit ("2-3 m from the 2 chairs") is undecided (rule
                  "undecided_range") -- a number followed by a length or angle unit is converted to metres / degrees and
                  preferred (unit-carrying values that agree within 2 % after conversion, "2.4 m (7.9 ft)", are one value:
                  the first), and the answer is parsed only when it names exactly ONE value. A range is two numbers joined
                  by a hyphen or dash, single or doubled ("2-3 m", "2 -- 3 m"; "-", the minus sign and U+2010-U+2015), a
                  tilde ("2~3 m"; "~", U+223C, U+301C, U+FF5E, U+2053, U+02DC and the TeX commands \\sim, \\thicksim,
                  \\textasciitilde), an arrow ("2 → 3 m", "2 -> 3 m"), three dots ("2 ... 3 m"), "to", "up to", "through",
                  "till" or "until", or "between 2 and 3 meters"; an approximation sign or word -- a tilde, "about",
                  "around", "approximately", "roughly" -- may stand before the second number ("2 to about 3 m", "2 - ~3 m"),
                  and a range of percentages ("10-20%") is found before the percentages are deleted. A reference list
                  ("turns 1 and 2", "images 6-10": numbers joined by "and", "&", a hyphen, "to" or "through") never takes a
                  part of a number, nor a number that goes on as a decimal or carries a unit ("turn 3 - 45 degrees" answers
                  45), and in an Estimation answer the word "turn" / "round" before such a number is no reference ("turn
                  90 degrees" answers 90).
                  A tilde or "up to" after a reference continues no list ("turn 3 ~ 45 degrees" answers 45), and the
                  number after it forms no range with a number before the reference ("2.4 m (images 6~10)" answers 2.4).
    Counting /    exact integer match as the official code (``int(float(pred)) == int(gt)``). ``float()`` is tried first; otherwise
    Temporal-loc  the integers named by digits ("3", "turn 3", "3rd"), by the official number words zero..ten (word-bounded; the
                  official substring test reads "none" as 1) plus "none" = 0, and by ordinal words are collected, and the answer
                  is parsed only when it names exactly one value (Counting ignores turn references such as "seen in turn 2",
                  and in a Counting answer the word "turn" / "round" before ANY number is such a reference, also before a
                  number that goes on as a decimal or carries a unit -- a count has neither, so "3 after I turn 90 degrees"
                  answers 3; Temporal-loc reads "turn2" / "T2" as turn 2 and, when the line holds a turn reference with a
                  digit, does not count the words "first" and "one" outside such a reference: "turn 2, when I first saw it"
                  -- unless the word stands next to a joining word or sign ("and", "&", a comma, a semicolon, "then",
                  "plus"), where it names a second turn: "turn 3 and the first" is undecided).
    not scored    rows of type "None" (never loaded). An empty or missing prediction scores 0 and counts as unparsed; the
                  official script drops such rows from the denominator instead (declared deviation).
    Aggregates    ``per_type`` = mean score per official leaf type; ``official`` = the official collect_results tables ("full":
                  15 merged types, "overall": A_state / A_info / AO, Judgement / Estimation / Temporal-loc / Counting and
                  Overall = the unweighted mean of the eight category-by-format cells), computed from the leaf means; when a
                  leaf type is absent (small cohorts) a composite is the mean of the components that exist and
                  ``official_complete`` is False. ``overall_official`` = Overall; ``overall_item_mean`` (= ``overall_accuracy``)
                  = the plain mean of the item scores, the quantity the paired item-level comparison uses.
    Sensitivities (no effect on ``score``) ``score_official``: the official functions applied without the guards and without the
                  tolerant number reading (process_answer -> LCS argmax / float() / the official enumeration rule) to the same
                  extracted text; ``sensitivity_no_lcs_fallback``: Judgement credits obtained through the LCS fallback removed;
                  ``sensitivity_letters_unparsed`` (row field ``score_letters_unparsed``): answers read as an option letter
                  (every letter form of the Judgement rule 2) left unparsed;
                  ``sensitivity_no_mixed_orientation``: items whose frames mix portrait and landscape removed (row flag
                  ``mixed_orientation``; a tool that needs same-size images can fail on them).
    Priors        ``blind_baselines``: per type the uniform chance (1 / options), the majority gold text and gold position, the
                  best constant integer (count kinds) and the constant that maximises the mean MRA (Estimation), combined with
                  the official composite formula. ``chance_uniform_option_items_only`` is the uniform chance over the option
                  items alone -- NOT a chance level for ``overall_item_mean`` (numeric and count items have no uniform chance);
                  the floor to compare the item mean with is ``blind_baselines.overall_item_mean``.
Nothing in the scorer depends on which arm produced the text.

Reference: https://github.com/OpenRobotLab/OST-Bench (evaluation/OST_evaluator.py, models/*_baseline.py);
https://huggingface.co/datasets/rbler/OST-Bench
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from spatial_agent.evals.base import BaseBenchmark, BaseBenchmarkSample
from spatial_agent.evals.scoring import get_prediction, write_json, write_results_summary

DATA_FILE = "OST_bench.json"
IMAGE_DIR = "image_upload"            # img.zip unpacks to image_upload/<scan_id>/<file>
MAX_FRAMES = 32                       # frames returned per sample (turn-aware rule, see turn_frame_positions)
LOWRES_SHORT_EDGE = 480               # lowres = native short edge below this many pixels
SIZE_PROBE_WORKERS = 8                # threads used to read image headers
NO_QUESTION_TYPE = "None"             # official skip_type: a turn with images only
LCS_MIN_COVERAGE = 0.6                # guard of the LCS fallback: the LCS must cover this share of the answer AND of the option
LCS_MIN_OPTION_CHARS = 6              # guard of the LCS fallback: never chooses an option shorter than this ("Yes", "No", "left", "right")
UNIT_AGREEMENT = 0.02                 # unit-carrying values within this relative distance of the first are one value ("2.4 m (7.9 ft)")
ANSWER_LINE_MAX_CHARS = 300           # the tolerant rules read one answer line of at most this length (a sentence, not a passage)
ANSWER_PROMPT = ("Answer with the exact text of the option you choose, or with a single number when a numerical value is "
                 "requested.")
DOWNLOAD_HINT = ("download OST_bench.json and img.zip from HF rbler/OST-Bench and unzip img.zip inside the data directory "
                 "(it unpacks to image_upload/<scan_id>/)")

SOURCES = ["scannet", "matterport3d", "arkitscenes"]
_SOURCE_PATTERNS = (
    ("scannet", re.compile(r"scene\d{4}_\d{2}\Z")),
    ("matterport3d", re.compile(r"\d+mp3d_\d{4}_region\d+\Z")),
    ("arkitscenes", re.compile(r"Validation_\d+\Z")),
)

CATEGORIES = ["Agent_state", "Agent_visible_info", "Agent_object_spatial"]
FORMATS = ["Judgement", "Estimation", "Temporal-loc", "Counting"]
ANSWER_KINDS = ["option", "numeric", "count"]
KIND_OF_FORMAT = {"Judgement": "option", "Estimation": "numeric", "Temporal-loc": "count", "Counting": "count"}
_TYPE_RE = re.compile(
    r"\A(Agent_state|Agent_visible_info|Agent_object_spatial)-([a-z]+)\((Judgement|Estimation|Temporal-loc|Counting)(\d?)\)\Z")

TYPES = [   # the 20 official leaf types, in the order of the official composite formulas
    "Agent_state-orientation(Judgement)", "Agent_state-position(Judgement)",
    "Agent_state-orientation(Estimation)", "Agent_state-position(Estimation)",
    "Agent_visible_info-existence(Judgement)", "Agent_visible_info-order(Judgement)", "Agent_visible_info-diversity(Judgement)",
    "Agent_visible_info-existence(Temporal-loc1)", "Agent_visible_info-existence(Temporal-loc2)",
    "Agent_visible_info-quantity(Counting)",
    "Agent_object_spatial-direction(Judgement1)", "Agent_object_spatial-direction(Judgement2)",
    "Agent_object_spatial-direction(Judgement3)",
    "Agent_object_spatial-distance(Judgement1)", "Agent_object_spatial-distance(Judgement2)",
    "Agent_object_spatial-distance(Judgement3)",
    "Agent_object_spatial-direction(Estimation)", "Agent_object_spatial-distance(Estimation)",
    "Agent_object_spatial-direction(Temporal-loc)", "Agent_object_spatial-distance(Temporal-loc)",
]
SUB_CATEGORIES = [
    "Agent_state-orientation", "Agent_state-position",
    "Agent_visible_info-existence", "Agent_visible_info-order", "Agent_visible_info-diversity", "Agent_visible_info-quantity",
    "Agent_object_spatial-direction", "Agent_object_spatial-distance",
]
FRAME_BUCKETS = ["01-08", "09-16", "17-24", "25-32", "33-50"]      # by frames observed; the last bucket is subsampled to 32

# ── official aggregation (OST_evaluator.collect_results) as data ─────────────────────────────────────────────────────────────
# merged type -> its numbered leaf types (the official mean of the leaf means); every other leaf type is its own merged type
OFFICIAL_MERGED: "OrderedDict[str, List[str]]" = OrderedDict([
    ("Agent_object_spatial-direction(Judgement)", [f"Agent_object_spatial-direction(Judgement{i})" for i in range(1, 4)]),
    ("Agent_object_spatial-distance(Judgement)", [f"Agent_object_spatial-distance(Judgement{i})" for i in range(1, 4)]),
    ("Agent_visible_info-existence(Temporal-loc)", ["Agent_visible_info-existence(Temporal-loc1)",
                                                    "Agent_visible_info-existence(Temporal-loc2)"]),
])
# composite -> components, in the official order of summation; a component is a merged type or an EARLIER composite
OFFICIAL_COMPOSITES: "OrderedDict[str, List[str]]" = OrderedDict([
    ("A_state(Judge)", ["Agent_state-orientation(Judgement)", "Agent_state-position(Judgement)"]),
    ("A_state(Esti)", ["Agent_state-orientation(Estimation)", "Agent_state-position(Estimation)"]),
    ("A_state", ["Agent_state-orientation(Estimation)", "Agent_state-position(Estimation)",
                 "Agent_state-orientation(Judgement)", "Agent_state-position(Judgement)"]),
    ("A_info(Judge)", ["Agent_visible_info-existence(Judgement)", "Agent_visible_info-order(Judgement)",
                       "Agent_visible_info-diversity(Judgement)"]),
    ("A_info(Temp)", ["Agent_visible_info-existence(Temporal-loc)"]),
    ("A_info(Count)", ["Agent_visible_info-quantity(Counting)"]),
    ("A_info", ["Agent_visible_info-existence(Judgement)", "Agent_visible_info-order(Judgement)",
                "Agent_visible_info-diversity(Judgement)", "Agent_visible_info-existence(Temporal-loc)",
                "Agent_visible_info-quantity(Counting)"]),
    ("AO(Judge)", ["Agent_object_spatial-direction(Judgement)", "Agent_object_spatial-distance(Judgement)"]),
    ("AO(Esti)", ["Agent_object_spatial-direction(Estimation)", "Agent_object_spatial-distance(Estimation)"]),
    ("AO(Temp)", ["Agent_object_spatial-direction(Temporal-loc)", "Agent_object_spatial-distance(Temporal-loc)"]),
    ("AO", ["AO(Judge)", "AO(Esti)", "AO(Temp)"]),
    ("Judgement", ["Agent_object_spatial-direction(Judgement)", "Agent_object_spatial-distance(Judgement)",
                   "Agent_visible_info-existence(Judgement)", "Agent_visible_info-order(Judgement)",
                   "Agent_visible_info-diversity(Judgement)", "Agent_state-orientation(Judgement)",
                   "Agent_state-position(Judgement)"]),
    ("Estimation", ["Agent_object_spatial-direction(Estimation)", "Agent_object_spatial-distance(Estimation)",
                    "Agent_state-orientation(Estimation)", "Agent_state-position(Estimation)"]),
    ("Temporal-loc", ["Agent_visible_info-existence(Temporal-loc)", "Agent_object_spatial-direction(Temporal-loc)",
                      "Agent_object_spatial-distance(Temporal-loc)"]),
    ("Counting", ["Agent_visible_info-quantity(Counting)"]),
    ("Overall", ["A_state(Judge)", "A_state(Esti)", "A_info(Judge)", "A_info(Temp)", "A_info(Count)", "AO(Judge)", "AO(Esti)",
                 "AO(Temp)"]),
])
_LEAF_TO_MERGED = {leaf: merged for merged, leaves in OFFICIAL_MERGED.items() for leaf in leaves}
SUBTYPES = list(OrderedDict.fromkeys(_LEAF_TO_MERGED.get(t, t) for t in TYPES))     # the 15 official merged types
LEADERBOARD_COLUMNS = ["Overall", "A_state", "A_info", "AO", "Judgement", "Temporal-loc", "Counting", "Estimation"]

# ── the official prompt template (checked at load; the JSON sentence is the part this harness replaces) ───────────────────────
_UM_HEAD = "For the {turn} turn, these are the {n} images you took in chronological order. The question for this turn is: "
_UM_MID = " To answer this question, you need to combine image/coordinate information from past turns. "
_UM_JSON_RE = re.compile(r"\s*Give me your answer and your reason in a JSON format\(\{answer:(?:str|float/int), reason:str\}\)\s*\Z")
_SYSTEM_PROMPT_RE = re.compile(r"\(a total of (\d+) turns\)\. In each turn, I will provide you with (\d+) images")
_REF_TURN_RE = re.compile(r"end of (?:the )?(?:turn (\d+)|(\d+) turn)")


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 1. The official evaluator, ported (evaluation/OST_evaluator.py)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

OFFICIAL_NUM_MAPPING = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                        "nine": 9, "ten": 10}


def official_lcs(str1: str, str2: str) -> int:
    """``longest_common_subsequence`` of the official Judgement_evalution: the plain dynamic programme (two rolling rows
    instead of the official numpy table; the same recurrence and the same result)."""
    m, n = len(str1), len(str2)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        ci = str1[i - 1]
        for j in range(1, n + 1):
            if ci == str2[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[n]


def lcs_length(a: str, b: str) -> int:
    """Length of the longest common subsequence, bit-parallel (Allison-Dix / Hyyro): the same value as ``official_lcs`` for
    every pair of strings (only the algorithm differs) and fast enough for a long reply."""
    if not a or not b:
        return 0
    if len(a) > len(b):
        a, b = b, a                                    # the bit vector runs over the shorter string
    masks: Dict[str, int] = {}
    for i, ch in enumerate(a):
        masks[ch] = masks.get(ch, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for ch in b:
        u = v & masks.get(ch, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count("1")


def official_judgement(pred: Any, gt: str, options: Sequence[str]) -> float:
    """``Judgement_evalution``: the option with the largest LCS against the prediction (both stripped and lower-cased; the
    first such option on ties, as np.argmax) is the model's choice; 1.0 when it is the gold option."""
    gt = gt.replace('"', "")
    assert gt in options
    pred = str(pred)
    scores = [lcs_length(pred.strip().lower(), option.strip().lower()) for option in options]
    option_idx = scores.index(max(scores))
    return float(gt == options[option_idx])


def official_estimation(pred: Any, gt: Any) -> float:
    """``Estimation_evaluation``: 0.1 * the number of thresholds c in 0.50, 0.55, .., 0.95 with |gt - pred| / |gt| < 1 - c
    (the official expressions, so the float arithmetic is the same). A zero gold would divide by zero in the official code;
    it scores 1.0 only for an exact zero here (no Estimation gold is zero)."""
    try:
        pred = float(pred)
        gt = float(gt)
    except (TypeError, ValueError):
        return 0.0
    if gt == 0:
        return 1.0 if pred == 0 else 0.0
    delta_ratio = abs(gt - pred) / abs(gt)
    citerion_list = [0.5 + 0.05 * i for i in range(10)]
    metric = 0.1 * sum([int(delta_ratio < 1 - citerion) for citerion in citerion_list])
    return metric


def official_enumeration(pred: Any, gt: Any) -> float:
    """``Enumeration_evalution`` (Counting and Temporal-loc): a prediction text that CONTAINS one of the words zero..ten (first
    hit in that order; a substring test, so "none" reads as 1) becomes that number; then int(float(pred)) == int(gt)."""
    try:
        if isinstance(pred, str):
            for word in OFFICIAL_NUM_MAPPING:
                if word in pred.lower():
                    pred = OFFICIAL_NUM_MAPPING[word]
                    break
        pred = int(float(pred))
        gt = int(gt)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return float(pred == gt)


def official_process_answer(raw_answer: Any) -> str:
    """``process_answer``: the "answer" field of a {answer, reason} reply, or the reply itself when it does not contain both
    words ("answer" and "reason"); "" when it contains both words but no ``"answer":`` / ``answer:`` key."""
    if isinstance(raw_answer, list):
        raw_answer = raw_answer[0]
    raw_answer = str(raw_answer).replace("'", '"')
    if "reason" not in raw_answer or "answer" not in raw_answer:
        answer_text = raw_answer
    elif '"answer":' in raw_answer:
        answer_text = raw_answer.split('"answer":')[1].split('"reason"')[0].split("\n")[0].strip().strip(",").strip()
    elif "answer:" in raw_answer:
        answer_text = raw_answer.split("answer:")[1].split("reason")[0].split("\n")[0].strip().strip(",").strip()
    else:
        answer_text = ""
    return answer_text.strip('"')


def official_collect_results(static_results: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """``collect_results`` verbatim: needs the mean score of all 20 leaf types (KeyError otherwise) -> (full_dict, overall_dict)."""
    full_dict: Dict[str, float] = {}
    full_dict["Agent_object_spatial-direction(Judgement)"] = sum(
        [static_results[f"Agent_object_spatial-direction(Judgement{i})"] for i in range(1, 4)]) / 3.0
    full_dict["Agent_object_spatial-distance(Judgement)"] = sum(
        [static_results[f"Agent_object_spatial-distance(Judgement{i})"] for i in range(1, 4)]) / 3.0
    full_dict["Agent_visible_info-existence(Temporal-loc)"] = (
        static_results["Agent_visible_info-existence(Temporal-loc1)"]
        + static_results["Agent_visible_info-existence(Temporal-loc2)"]) / 2.0
    for type_name in sorted(list(static_results.keys())):
        if "1)" in type_name or "2)" in type_name or "3)" in type_name:
            continue
        full_dict[type_name] = static_results[type_name]

    f = full_dict
    o: Dict[str, float] = {}
    o["A_state(Judge)"] = (f["Agent_state-orientation(Judgement)"] + f["Agent_state-position(Judgement)"]) / 2.0
    o["A_state(Esti)"] = (f["Agent_state-orientation(Estimation)"] + f["Agent_state-position(Estimation)"]) / 2.0
    o["A_state"] = (f["Agent_state-orientation(Estimation)"] + f["Agent_state-position(Estimation)"]
                    + f["Agent_state-orientation(Judgement)"] + f["Agent_state-position(Judgement)"]) / 4.0
    o["A_info(Judge)"] = (f["Agent_visible_info-existence(Judgement)"] + f["Agent_visible_info-order(Judgement)"]
                          + f["Agent_visible_info-diversity(Judgement)"]) / 3.0
    o["A_info(Temp)"] = f["Agent_visible_info-existence(Temporal-loc)"]
    o["A_info(Count)"] = f["Agent_visible_info-quantity(Counting)"]
    o["A_info"] = (f["Agent_visible_info-existence(Judgement)"] + f["Agent_visible_info-order(Judgement)"]
                   + f["Agent_visible_info-diversity(Judgement)"] + f["Agent_visible_info-existence(Temporal-loc)"]
                   + f["Agent_visible_info-quantity(Counting)"]) / 5.0
    o["AO(Judge)"] = (f["Agent_object_spatial-direction(Judgement)"] + f["Agent_object_spatial-distance(Judgement)"]) / 2.0
    o["AO(Esti)"] = (f["Agent_object_spatial-direction(Estimation)"] + f["Agent_object_spatial-distance(Estimation)"]) / 2.0
    o["AO(Temp)"] = (f["Agent_object_spatial-direction(Temporal-loc)"] + f["Agent_object_spatial-distance(Temporal-loc)"]) / 2.0
    o["AO"] = (o["AO(Judge)"] + o["AO(Esti)"] + o["AO(Temp)"]) / 3.0
    o["Judgement"] = (f["Agent_object_spatial-direction(Judgement)"] + f["Agent_object_spatial-distance(Judgement)"]
                      + f["Agent_visible_info-existence(Judgement)"] + f["Agent_visible_info-order(Judgement)"]
                      + f["Agent_visible_info-diversity(Judgement)"] + f["Agent_state-orientation(Judgement)"]
                      + f["Agent_state-position(Judgement)"]) / 7.0
    o["Estimation"] = (f["Agent_object_spatial-direction(Estimation)"] + f["Agent_object_spatial-distance(Estimation)"]
                       + f["Agent_state-orientation(Estimation)"] + f["Agent_state-position(Estimation)"]) / 4.0
    o["Temporal-loc"] = (f["Agent_visible_info-existence(Temporal-loc)"] + f["Agent_object_spatial-direction(Temporal-loc)"]
                         + f["Agent_object_spatial-distance(Temporal-loc)"]) / 3.0
    o["Counting"] = f["Agent_visible_info-quantity(Counting)"]
    o["Overall"] = (o["A_state(Judge)"] + o["A_state(Esti)"] + o["A_info(Judge)"] + o["A_info(Temp)"] + o["A_info(Count)"]
                    + o["AO(Judge)"] + o["AO(Esti)"] + o["AO(Temp)"]) / 8.0
    return full_dict, o


def collect_results(static_results: Dict[str, float]) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]], bool]:
    """The official aggregation for a possibly incomplete set of leaf types -> (full, overall, complete). With all 20 leaf
    types this is ``official_collect_results`` (same components, same order of summation, hence the same floats);
    otherwise every merged type / composite is the unweighted mean of its components that exist (None when none does) and
    ``complete`` is False."""
    full: Dict[str, Optional[float]] = OrderedDict()
    for merged in SUBTYPES:
        leaves = OFFICIAL_MERGED.get(merged, [merged])
        vals = [static_results[t] for t in leaves if t in static_results]
        if len(leaves) == 1:
            full[merged] = vals[0] if vals else None
        else:
            full[merged] = (sum(vals) / float(len(vals))) if vals else None
    table: Dict[str, Optional[float]] = dict(full)
    overall: Dict[str, Optional[float]] = OrderedDict()
    for name, parts in OFFICIAL_COMPOSITES.items():
        vals = [table[p] for p in parts if table.get(p) is not None]
        if len(parts) == 1:
            overall[name] = vals[0] if vals else None
        else:
            total = 0.0
            for i, v in enumerate(vals):                  # left-to-right, as the official expressions
                total = v if i == 0 else total + v
            overall[name] = (total / float(len(vals))) if vals else None
        table[name] = overall[name]
    complete = all(t in static_results for t in TYPES)
    return full, overall, complete


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 2. Answer text: the same text from the agent's raw final answer and from cot_baseline._extract_boxed's output
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

# The constants and the three helpers below are the TeX / box machinery of spatial_agent/evals/embspatial.py, copied
# verbatim so the module is self-contained.
_PUNCT_NORMALISE = str.maketrans({
    "（": "(", "）": ")", "：": ":", "．": ".", "，": ",", "－": "-", "–": "-", "—": "-",
    "“": '"', "”": '"', "‘": "'", "’": "'", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00a0": " ",
})
# Explicit answer markers. A marker phrase counts when a connector follows it ("is" / "would be" / "should be", ":" / "=" /
# "-"), so neither "To answer A question ..." nor "X is the correct answer because ... Y" is a marker (the text after such
# a phrase is an explanation, not the answer). A hyphen directly followed by a digit is no connector: there it is a minus
# sign ("The answer is -90 degrees" answers -90, not 90); a spaced hyphen stays a connector ("Final answer - 2.4 m"), as in
# the number readers, which take only a hyphen glued to the digits as a sign. A marker phrase that stands alone on its line
# like a heading ("Final answer", line break, "2.4 m"; "#" marks and "The" / "My" may precede it) is a marker as well: the
# answer is the next line.
_MARKER_PHRASE = (r"(?i:final\s+answer|correct\s+answer|best\s+answer|the\s+answer|best\s+option|correct\s+option|"
                  r"best\s+choice|correct\s+choice|answer)")
_MARKER_SIGN = r"(?:[:=]|-(?!\.?\d))"
_STRONG_HEAD = (r"(?:" + _MARKER_PHRASE + r"\b\s*(?:(?i:is|would\s+be|should\s+be)\s*" + _MARKER_SIGN + r"?|" + _MARKER_SIGN
                + r")\s*|(?m:^)[ \t#]*(?i:(?:the|my)\s+)?" + _MARKER_PHRASE + r"[ \t]*\r?\n\s*)")
# TeX text wrappers (content without braces; applied repeatedly, so nested wrappers unwrap inside-out), math delimiters
# around a whole snippet, and the opening of a \boxed{} (closed by brace counting, so any nesting depth works).
_TEX_WRAP_RE = re.compile(
    r"\\(?:text|textbf|textit|textrm|texttt|textsf|mathrm|mathbf|mathit|mathsf|mathtt|operatorname)\s*\{([^{}]*)\}")
_MATH_DELIM_RE = re.compile(r"\A(?:\$\$(.*?)\$\$|\$([^$]*)\$|\\\((.*?)\\\)|\\\[(.*?)\\\])\Z", re.DOTALL)
_BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")


def _normalise(s: str) -> str:
    """NFKC (full-width / enclosed letters and punctuation -> ASCII) followed by the punctuation table."""
    return unicodedata.normalize("NFKC", str(s)).translate(_PUNCT_NORMALISE)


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


_MARKER_RE = re.compile(_STRONG_HEAD)


def _braces_balanced(text: str) -> bool:
    """True when every "{" of ``text`` is closed and no "}" closes nothing."""
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


# The pattern of the no-tool entrypoint's answer extraction (cot_baseline._extract_boxed), copied character for character:
# greedy, so it spans from the FIRST "\boxed{" to the LAST "}" of the text, with at least one character between them.
_EXTRACTION_RE = re.compile(r"\\boxed\{(.+)\}", re.DOTALL)


def _extract_like_baseline(text: str) -> str:
    """One application of the no-tool entrypoint's extraction: the stripped text between the first "\\boxed{" and the last
    "}", or ``text`` itself when the pattern does not occur."""
    m = _EXTRACTION_RE.search(text)
    return m.group(1).strip() if m else text


def _reduce_like_extraction(text: str) -> str:
    """Apply ``_extract_like_baseline`` until the text holds a "}" that closes nothing (the mark of an extraction output
    whose first box was followed by more text: it is left as it is) or the extraction no longer changes it. For a text R
    without an unmatched "}", ``_reduce_like_extraction(R) == _reduce_like_extraction(_extract_like_baseline(R))`` by
    definition, which is what makes the two scoring paths read the same string. Every application removes at least the
    eight characters of "\\boxed{" and "}", so the loop ends."""
    while _unmatched_close(text) < 0:
        reduced = _extract_like_baseline(text)
        if reduced == text:
            break
        text = reduced
    return text


def _strip_empty_boxes(s: str, spans: List[Tuple[int, int, str, bool]]) -> Tuple[str, List[Tuple[int, int, str, bool]]]:
    """Cut ``s`` at the start of its trailing empty boxes (a ``\\boxed{}`` whose content is empty after TeX unwrapping, or a
    bare trailing ``\\boxed{``) -> (shortened text, remaining spans)."""
    while spans and not _unwrap_tex(spans[-1][2]):
        s, spans = s[:spans[-1][0]].rstrip(), spans[:-1]
    return s, spans


def final_snippet(prediction: Any, _depth: int = 0) -> Tuple[str, str]:
    """The text that is read for an answer -> (snippet, kind); kind is "boxed" (content of the last complete ``\\boxed{}``),
    "boxed_fragment" (content of a lone unterminated ``\\boxed{``: a reply cut inside its only box) or "plain" (no box in the
    text handed over: the whole text). The snippet is the same on both scoring paths; the kind describes the text that was
    handed over, so it is "plain" for an answer whose box the baseline's extraction had already removed.

    The agent arm hands over the raw final answer R, the baseline arm E(R) = cot_baseline._extract_boxed(R): the text between
    the FIRST "\\boxed{" and the LAST "}" of R (R itself when that pattern does not occur). Both must resolve to the same
    snippet. This is guaranteed by construction for every reply R that holds no "}" that closes nothing (prose and boxes
    with balanced braces, cut anywhere or not): the text is first reduced with ``_reduce_like_extraction`` -- E is applied
    to it, repeatedly, until the result holds an unmatched "}" or E no longer changes it -- so R and E(R) reach the rules
    below as the SAME string. (A raw reply that itself holds a stray unmatched "}" is indistinguishable from an E output and
    is read as one.) The rules then read that string:
      * complete boxes: the last complete box. A trailing unterminated box after a complete one (a truncated reply) is
        ignored, because E(R) ends at the last "}" and never sees it ("\\boxed{D} .. I'll write \\boxed{" -> "D" on both paths).
      * E(R) of a reply with several boxes ("A} .., but on reflection \\boxed{C"): the trailing unterminated box IS R's last
        box. It is recognised by an unmatched "}" before it (the close of the box whose opener E stripped) and by its own
        braces being balanced (it was a complete box).
      * a lone unterminated box without any complete box (a reply truncated inside its only box) is read as it stands when
        its content holds no "}"; when it does, E cuts the content at its last "}" ("\\boxed{\\text{Yes} or \\text{No" ->
        "\\text{Yes") and that remainder is what is read on both paths.
      * E(R) of a single box followed by prose that holds a brace pair ("B}. Wait, the answer is C {x"): no box left; the text
        up to the first unmatched "}" is the box's content.
      * trailing empty boxes (and a bare trailing "\\boxed{") are noise and are cut off, also after an unterminated trailing
        box has been dropped, so an earlier non-empty box is read ("\\boxed{No} .. \\boxed{} .. \\boxed{Ye" -> "No"). A reply
        whose only boxes are empty has NO answer: E(R) of such a reply starts with the "}" of the stripped box when a later
        "}" exists ("Closer. \\boxed{} {note}" -> "} {note"), so the text before the box cannot be read on that path, and it
        is not read on the raw path either.
      * a box inside the chosen content is resolved the same way ("\\boxed{\\boxed{No}}").
    Punctuation is normalised and TeX wrappers removed first, so "\\text{No}" and "\\boxed{\\text{No}}" both give "No"."""
    text = ("" if prediction is None else str(prediction)).replace("\u00ba", "\u00b0").replace("\u02da", "\u00b0")   # "90º" -> "90°"
    reduced = _reduce_like_extraction(text)
    extracted = reduced != text                                         # a box was stripped by the reduction
    s = _unwrap_tex(_normalise(reduced), peel_boxed=False)
    spans = _boxed_spans(s)
    had_box = bool(spans)
    s, spans = _strip_empty_boxes(s, spans)                             # empty boxes / a bare trailing "\boxed{"
    remnant = False
    if spans and not spans[-1][3]:                                      # a trailing unterminated box
        frag_start, _frag_end, content, _complete = spans[-1]
        if _unmatched_close(s[:frag_start]) >= 0:
            keep = remnant = _braces_balanced(content)                  # E-remnant: R's last complete box (else R was truncated)
        else:
            keep = len(spans) == 1                                      # raw text: only a lone truncated box is read
        if not keep:
            s, spans = _strip_empty_boxes(s[:frag_start].rstrip(), spans[:-1])    # ... and the empty boxes before it
    if spans:
        snippet, kind = _unwrap_tex(spans[-1][2]), ("boxed" if spans[-1][3] or remnant else "boxed_fragment")
    else:
        cut = _unmatched_close(s)
        if cut < 0:
            if had_box:
                return "", "boxed"                                      # only empty boxes: no answer on either path
            return s, ("boxed" if extracted else "plain")
        snippet, kind = _unwrap_tex(s[:cut]), "boxed"                   # "B}. Wait, the answer is C {x": the box ended there
    if _depth < 8 and _BOXED_OPEN_RE.search(snippet):                   # a box inside the chosen content
        inner, _inner_kind = final_snippet(snippet, _depth + 1)
        return inner, kind
    return snippet, kind


# An apostrophe used as a quotation mark (not between two letters): the ones the answer-key reading turns into double quotes.
_QUOTE_APOSTROPHE_RE = re.compile(r"(?<![A-Za-z])'|'(?![A-Za-z])")


def _answer_field(text: str) -> Tuple[str, bool]:
    """The official ``process_answer`` field extraction, applied only when ``text`` carries an answer key: ``"answer":`` (with
    or without a "reason" field) or ``answer:`` together with the word "reason" ({answer: Yes, reason: ..}). Unlike the
    official function, a text that merely contains the words "answer" and "reason" is left as it is (the official code blanks
    it), a closing "}" left behind when there is no reason field is removed, and only an apostrophe that is not inside a
    word is turned into a double quote ({'answer': 'No'}), so a contraction in the value keeps its apostrophe ("isn't
    farther") and the negation rules see it. -> (answer text, key found)."""
    t = _QUOTE_APOSTROPHE_RE.sub('"', text)
    if '"answer":' in t:
        v = t.split('"answer":')[1].split('"reason"')[0].split("\n")[0]
    elif "answer:" in t and "reason" in t:
        v = t.split("answer:")[1].split("reason")[0].split("\n")[0]
    else:
        return text, False
    v = v.strip().strip(",").strip().rstrip("}").strip().strip(",").strip().strip('"').strip()
    return v, True


def _strip_wrapping(s: str) -> str:
    """Remove markdown emphasis, wrapping quotes, one pair of wrapping brackets and a final period from an answer text."""
    s = re.sub(r"[\*`]+", "", s).strip()
    prev = None
    while s and s != prev:
        prev = s
        s = s.strip().strip("\"'").strip()
        if len(s) >= 2 and (s[0], s[-1]) in (("(", ")"), ("[", "]")) and _brackets_wrap(s):
            s = s[1:-1].strip()
        if s.endswith(".") and not s.endswith(".."):
            s = s[:-1].rstrip()
    return s


def _brackets_wrap(s: str) -> bool:
    """True when the first bracket of ``s`` is closed by its last character ("(Yes)" but not "(a) or (b)")."""
    opener, closer = s[0], s[-1]
    depth = 0
    for i, ch in enumerate(s):
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i == len(s) - 1
    return False


def answer_text(prediction: Any) -> Tuple[str, str, str, Optional[str]]:
    """(answer text, source, snippet, answer line): the cleaned answer of a model output; where it came from ("boxed" /
    "boxed_fragment" / "plain", "+json" when an answer key was read, "+marker" when the text after an answer marker is used:
    a marker phrase with a connector, or a marker phrase alone on its line);
    the snippet before the key / marker step (what ``score_official`` hands to the official functions); and the ONE line the
    tolerant rules may read -- the answer itself when it is a single line, else the first line after an answer marker, None
    for a multi-line text without a marker (a reasoning passage) or a line longer than ANSWER_LINE_MAX_CHARS."""
    snippet, kind = final_snippet(prediction)
    ans, used_key = _answer_field(snippet)
    ans = _strip_wrapping(ans)
    source = kind + ("+json" if used_key else "")
    marker = False
    ms = list(_MARKER_RE.finditer(ans))
    if ms:
        tail = _strip_wrapping(ans[ms[-1].end():])
        if tail:
            ans, source, marker = tail, source + "+marker", True
    lines = [ln for ln in ans.splitlines() if ln.strip()]
    line = _strip_wrapping(lines[0]) if lines and (len(lines) == 1 or marker) else None
    if line is not None and not 0 < len(line) <= ANSWER_LINE_MAX_CHARS:
        line = None
    return ans, source, snippet, line


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 3. Reading the answer: option / number / integer
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

_UNICODE_HYPHEN_RE = re.compile(r"[\u2010-\u2015]")     # hyphen, non-breaking hyphen, figure dash, en dash, em dash, horizontal bar


def _ascii_hyphens(s: str) -> str:
    """The text with the Unicode hyphens and dashes U+2010-U+2015 written as "-"."""
    return _UNICODE_HYPHEN_RE.sub("-", s)


def _words(s: str) -> List[str]:
    """Lower-cased alphanumeric words of a text ("Front-Left." -> ["front", "left"])."""
    return re.findall(r"[a-z0-9]+", _normalise(s).lower())


def _squeeze(s: str) -> str:
    """The text reduced to its lower-cased letters and digits ("Front-Left." / "front left" -> "frontleft"): the form in which
    an answer EQUALS an option (case, spacing, hyphenation and punctuation do not matter)."""
    return "".join(_words(s))


def _squeeze_no_articles(s: str) -> str:
    """``_squeeze`` without the words a / an / the ("table" == "the table"; "door, towel" == "the door, the towel")."""
    return "".join(w for w in _words(s) if w not in ("a", "an", "the"))


_PART_SPLIT_RE = re.compile(r"[,;&/]|\band\b", re.IGNORECASE)


def _parts(s: str) -> Tuple[str, ...]:
    """The comma / semicolon / "and"-separated parts of a text, squeezed and sorted: equal for "A, B" and "B and A"."""
    return tuple(sorted(p for p in (_squeeze(x) for x in _PART_SPLIT_RE.split(_normalise(s))) if p))


# A negator or an opposing prefix written as a separate word directly before an option name ("not farther", "isn't closer",
# "no closer", "anti clockwise"): only blanks may stand between the two ("No, closer" is not a negation).
_NEGATOR_BEFORE_RE = re.compile(r"(?:(?<![a-z0-9])(?:not|no|never|non|anti|counter)|n't)[ \t]+\Z")
# A lone option letter: "B", "b", "(B)", "[B]", "B)", "B." (quotes and markdown are removed before).
_LONE_LETTER_RE = re.compile(r"\A[(\[]?\s*([A-Za-z])\s*[)\]]?\s*\.?\Z")
# An option letter named with its noun, as the whole text: "option B", "choice (b)", "Answer B.", "Option: B", 'option "B"',
# also "the option B", "my choice B", "final answer B", "the correct choice B", and with "is": "my choice is B", "the option
# is: B".
_LETTER_PHRASE_RE = re.compile(r"(?i)\A(?:(?:the|my)\s+)?(?:(?:final|correct|best)\s+)?(?:option|choice|answer)(?:\s+is\b)?"
                               r"(?:\s*[:\-=]\s*|\s+|\s*(?=[(\[\"']))[(\[\"']?\s*([A-Za-z])\s*[)\]\"']?\s*\.?\Z")
# What separates letters offered side by side ("A or B", "A/B", "A, B", "option A and option B").
_LETTER_JOIN_RE = re.compile(r"(?i)\s*(?:\bor\b|\band\b|\bvs\b\.?|[/,;&])\s*")
# The words of a line for the negator test: letters and digits, an apostrophe inside a word kept ("isn't"), a hyphen splits.
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _named_options(text: str, options: Sequence[str]) -> List[Tuple[int, bool]]:
    """(index, negated) for every option that ``text`` names, by index: the option's words in order, separated by anything
    that is not a letter or digit, as whole words that are not glued by a hyphen to a neighbouring word ("anti-clockwise" does
    not name "clockwise"; the Unicode hyphens and dashes U+2010-U+2015 glue like "-"). Longer options are searched first and
    their occurrences masked, so an option whose text is part of a longer option is not counted inside it. ``negated`` is
    True when an occurrence of the option is directly preceded by a negator or an opposing prefix as a separate word (not,
    n't, no, never, non, anti, counter)."""
    original = _ascii_hyphens(_normalise(text).lower())
    low = original
    named: List[Tuple[int, bool]] = []
    for i in sorted(range(len(options)), key=lambda k: -len(_squeeze(options[k]))):
        words = _words(options[i])
        if not words:
            continue
        pattern = re.compile(r"(?<![a-z0-9])(?<![a-z0-9]-)" + r"[^a-z0-9]+".join(re.escape(w) for w in words)
                             + r"(?![a-z0-9])(?!-[a-z0-9])")
        hits = list(pattern.finditer(low))
        if hits:
            negated = any(_NEGATOR_BEFORE_RE.search(original[:m.start()]) for m in hits)
            named.append((i, negated))
            low = pattern.sub(lambda m: "|" * (m.end() - m.start()), low)       # same length: positions stay valid
    return sorted(named)


def _options_named(text: str, options: Sequence[str]) -> List[int]:
    """Indices of the options that ``text`` names (see ``_named_options``)."""
    return [i for i, _negated in _named_options(text, options)]


def lone_option_letter(ans: str, n_options: int) -> Optional[int]:
    """Position of the option a lone letter selects: the answer is ONE letter, upper or lower case, optionally in round or
    square brackets and / or followed by a period ("B", "b", "(B)", "[B]", "B)", "B."), and the letter is within the number
    of options (A = first option). None otherwise ("E" of four options, "B, because ..", "option B": the last one is a
    letter form of ``option_letter_form``)."""
    m = _LONE_LETTER_RE.match(ans.strip())
    if not m:
        return None
    k = ord(m.group(1).upper()) - ord("A")
    return k if 0 <= k < n_options else None


def option_letter_form(text: str, n_options: int) -> Optional[int]:
    """Position of the option that a letter form selects: the text IS a lone letter (``lone_option_letter``) or IS the phrase
    "option X" / "choice X" / "answer X" -- any case; "the" or "my" and one of "final" / "correct" / "best" may precede the
    noun; "is", a colon, a hyphen or an equals sign may follow it; the letter may stand in brackets or quotes and be
    followed by a period -- with a letter within the number of options. None otherwise ("option E" of four options, "option
    B is correct", "I choose B", "B, because ..")."""
    k = lone_option_letter(text, n_options)
    if k is not None:
        return k
    m = _LETTER_PHRASE_RE.match(text.strip())
    if not m:
        return None
    k = ord(m.group(1).upper()) - ord("A")
    return k if 0 <= k < n_options else None


def _edge_line_letter(lines: Sequence[str], n_options: int) -> Tuple[Optional[int], bool]:
    """An option letter on the first or the last line of a multi-line answer -> (position or None, clash): that line IS a
    letter form (a lone letter, or "option X" / "choice X" / "answer X"). Every line that is a letter form counts: when
    such lines name different letters the answer is undecided (clash True). A letter beyond the number of options, or
    letter forms on inner lines only, give (None, False)."""
    letters = [option_letter_form(_strip_wrapping(ln), 26) for ln in lines]
    if letters[0] is None and letters[-1] is None:
        return None, False
    named = {k for k in letters if k is not None}
    if len(named) > 1:
        return None, True
    k = named.pop()
    return (k if k < n_options else None), False


def _letters_side_by_side(line: str) -> bool:
    """True when the line consists of two or more letter forms that name different letters ("A or B", "A/B", "option A and
    option B")."""
    parts = [_strip_wrapping(p) for p in _LETTER_JOIN_RE.split(line) if p.strip()]
    if len(parts) < 2:
        return False
    letters = [option_letter_form(p, 26) for p in parts]
    return None not in letters and len(set(letters)) > 1


def _negators(text: str) -> "Counter[str]":
    """The negators of a text, counted: the words not, no, never, non, cannot and every word that ends in n't. Words are
    split at everything that is not a letter, a digit or an apostrophe inside a word, so a negator glued by a hyphen counts
    ("non-farther", "not-farther")."""
    return Counter(w for w in _WORD_TOKEN_RE.findall(_normalise(text).lower())
                   if w in ("not", "no", "never", "non", "cannot") or w.endswith("n't"))


def _negator_outside(line: str, option: str) -> bool:
    """True when ``line`` holds a negator that is not a word of ``option`` (or holds it more often than the option does)."""
    return bool(_negators(line) - _negators(option))


def resolve_option(ans: str, options: Sequence[str], line: Optional[str] = "") -> Tuple[Optional[int], str]:
    """Index of the option an answer text selects -> (index or None, rule). ``line`` is the answer line of ``answer_text``
    (default: ``ans`` itself when it is a single line). The Unicode hyphens and dashes U+2010-U+2015 of the answer are read
    as "-" by every rule. Rules, in order:
      * "option_exact": the answer equals one option up to case, spacing, hyphenation, punctuation and the articles a / an /
        the;
      * "option_parts": its comma / "and"-separated parts are those of exactly one option in another order ("B and A" for
        the option "A, B");
      * "option_letter": the answer is a lone letter within the number of options, or the phrase "option B" / "choice B" /
        "answer B" -- the option at that list position (``option_letter_form``);
      * "option_exact_line": exactly one option is matched exactly by a line of a multi-line answer (several -> "undecided");
      * on the answer line only, "option_named": exactly one option is named as whole words (several -> "undecided"; the one
        named option directly preceded by a negator or opposing prefix -> "undecided_negated");
      * "option_letter" again: the first or the last line of a multi-line answer is a letter form (letter lines that name
        different letters -> "undecided"). The option text of a line and of the answer line were tried before, so a text
        beats a letter;
      * on the answer line only: "undecided" for different letters side by side ("A or B"); then "lcs_fallback", the
        official LCS argmax, when the LCS covers at least LCS_MIN_COVERAGE = 60 % of the line and of the chosen option and
        that option has at least LCS_MIN_OPTION_CHARS = 6 characters -- but "undecided_negated" when the line holds a
        negator (not, no, never, non, cannot, a word ending in n't; also glued by a hyphen) that is not a word of the chosen option
        ("not counter-clockwise", "no further"), and "lcs_tie" when two options share the longest LCS (np.argmax would take
        the first);
      * else "no_option"."""
    if not ans.strip():
        return None, "empty"
    ans = _ascii_hyphens(ans)                           # U+2010-U+2015 are hyphens for every rule below
    if line:
        line = _ascii_hyphens(line)
    lines = [ln for ln in ans.splitlines() if ln.strip()]
    if line == "":
        line = ans.strip() if len(lines) == 1 and len(ans.strip()) <= ANSWER_LINE_MAX_CHARS else None
    squeezed = [_squeeze(o) for o in options]
    whole = _squeeze(ans)
    hits = [i for i, t in enumerate(squeezed) if t and t == whole]
    if len(hits) == 1:
        return hits[0], "option_exact"
    bare = _squeeze_no_articles(ans)
    hits = [i for i, o in enumerate(options) if bare and _squeeze_no_articles(o) == bare]
    if len(hits) == 1:
        return hits[0], "option_exact"                 # equal up to articles: "table" for the option "the table"
    parts = _parts(ans)
    if len(parts) > 1:
        hits = [i for i, o in enumerate(options) if _parts(o) == parts]
        if len(hits) == 1:
            return hits[0], "option_parts"
    letter = option_letter_form(ans, len(options))
    if letter is not None:
        return letter, "option_letter"                 # after the exact rules: an option text that is itself a letter wins
    if len(lines) > 1:
        by_line = sorted({i for ln in lines for i, t in enumerate(squeezed) if t and t == _squeeze(ln)})
        if len(by_line) == 1:
            return by_line[0], "option_exact_line"
        if len(by_line) > 1:
            return None, "undecided"
    named = _named_options(line, options) if line is not None else []
    if len(named) == 1:
        if named[0][1]:
            return None, "undecided_negated"           # "not farther", "anti clockwise": the option is named but negated
        return named[0][0], "option_named"
    if len(named) > 1:
        return None, "undecided"
    if len(lines) > 1:
        letter, clash = _edge_line_letter(lines, len(options))
        if clash:
            return None, "undecided"                   # letter lines that name different letters
        if letter is not None:
            return letter, "option_letter"             # a letter form on the first or the last line
    if line is None:
        return None, "no_option"                       # a multi-line passage without an answer line
    if _letters_side_by_side(line):
        return None, "undecided"                       # "A or B", "option A / option B"
    a = line.strip().lower()
    lens = [lcs_length(a, o.strip().lower()) for o in options]
    best = max(lens) if lens else 0
    if best <= 0:
        return None, "no_option"
    idx = lens.index(best)
    if 10 * best < round(10 * LCS_MIN_COVERAGE) * max(len(a), len(options[idx].strip())):   # LCS / longer text < 0.6 (integers)
        return None, "no_option"
    if len(options[idx].strip()) < LCS_MIN_OPTION_CHARS:
        return None, "no_option"                       # a short option ("No", "right") is chosen only by an exact or named match
    if lens.count(best) > 1:
        return None, "lcs_tie"                         # equally close to two options (np.argmax would take the first)
    if _negator_outside(line, options[idx]):
        return None, "undecided_negated"               # "not counter-clockwise", "no further": a negated near-miss
    return idx, "lcs_fallback"


_F = r"(?:\d+(?:\.\d+)?|\.\d+)"
_LENGTH_FACTORS = {
    "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
    "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0, "kilometre": 1000.0, "kilometres": 1000.0,
    "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01, "centimetre": 0.01, "centimetres": 0.01,
    "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001, "millimetre": 0.001, "millimetres": 0.001,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048, "inch": 0.0254, "inches": 0.0254,
}
_ANGLE_FACTORS = {
    "°": 1.0, "deg": 1.0, "degs": 1.0, "degree": 1.0, "degrees": 1.0,
    "rad": 180.0 / math.pi, "rads": 180.0 / math.pi, "radian": 180.0 / math.pi, "radians": 180.0 / math.pi,
}
_UNIT_FACTORS = {**_LENGTH_FACTORS, **_ANGLE_FACTORS}
_UNIT_ALT = ("(?:°|(?:" + "|".join(sorted((u for u in _UNIT_FACTORS if u.isalpha()), key=len, reverse=True))
             + r")(?![A-Za-z]))")
_NUMBER_RE = re.compile(r"(?i)(?<![\w.])(-?)(" + _F + r")(?:\s*-?\s*(" + _UNIT_ALT + r"))?")
_PM_RE = re.compile(r"(" + _F + r")\s*(?:±|\+/-|\+-|-/\+)\s*" + _F)
# A range: two numbers joined by a hyphen, single or doubled (the Unicode hyphens and dashes are mapped to "-" before), a
# tilde (the tilde characters below; the TeX commands and the NFKC form of U+02DC are mapped to "~" before), an arrow ("→",
# "->"), three dots, "to", "up to" / "upto", "through", "till" or "until": "2-3 m", "2 m - 3 m", "2 -- 3", "2~3", "2 → 3",
# "2 ... 3", "2 to 3", "2 up to 3", "2 through 3 m", "2 till 3". An approximation sign or word may stand between the
# connector and the second number: "2 to ~3 m", "2 - about 3 m", "between 2 and roughly 3 m".
_TILDE = r"[~\u223c\u301c\uff5e\u2053\u02dc]"
_APPROX = r"(?:(?:" + _TILDE + r"|\b(?:about|around|approximately|roughly)\b)\s*)?"
_RANGE_JOIN = r"(?:-{1,2}>?|\u2192|\.{3}|" + _TILDE + r"|\b(?:up\s*)?to\b|\bthrough\b|\btill\b|\buntil\b)"
_BETWEEN_RE = re.compile(r"(?i)\bbetween\s+(" + _F + r")(\s*" + _UNIT_ALT + r")?\s+and\s+" + _APPROX + r"(" + _F + r")(?![\w.]*%)")
_RANGE_RE = re.compile(r"(?i)(?<![\w.\-])(" + _F + r")(\s*" + _UNIT_ALT + r")?\s*" + _RANGE_JOIN + r"\s*" + _APPROX + r"("
                       + _F + r")(?![\w.]*%)")
_ALTERNATIVE_RE = re.compile(r"(?i)(?<![\w.])" + _F + r"(?:\s*" + _UNIT_ALT + r")?\s*(?:\bor\b|/|\bvs\b\.?)\s*-?" + _F)
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_PERCENT_RE = re.compile(r"(?i)[-+]?(?:\d+(?:\.\d+)?|\.\d+)\s*(?:%|percent\b)")
# A range of percentages ("10-20%", "10% to 20%", "between 10 and 20 percent"): the second number carries the percent sign.
_PERCENT_SIGN = r"\s*(?:%|percent\b)"
_PERCENT_RANGE_RE = re.compile(r"(?i)(?:(?<![\w.\-])" + _F + r"(?:" + _PERCENT_SIGN + r")?\s*" + _RANGE_JOIN + r"|\bbetween\s+" + _F
                               + r"(?:" + _PERCENT_SIGN + r")?\s+and\b)\s*" + _APPROX + _F + _PERCENT_SIGN)
# The number of a reference is a whole number: never a part of a longer number, not going on as a decimal and not carrying
# a unit ("turn 3 - 45 degrees", "turn 3 to 1.5" and "turn 90 degrees" hold the values 45, 1.5 and 90). For the number
# directly after the word "turn" / "round" this is the rule of the Estimation reader; see ``_COUNT_TURN_REF_RE``.
_REF_NUMBER = r"\d+(?!\d)(?!\.\d)(?!\s*" + _UNIT_ALT + r")"
# further numbers of a reference list ("turns 1 and 2", "images 6-10", "images 2 through 5")
_LIST_TAIL = r"(?:\s*(?:and|&|-|to|through)\s*" + _REF_NUMBER + r")*"
# A tilde or "up to" after a reference continues no list ("turn 3 ~ 45 degrees" answers 45): see ``_ref_gap``.
_AFTER_REF_RE = re.compile(r"(?i)\s*(?:" + _TILDE + r"|up\s*to\b)")
_VIEW_REF_RE = re.compile(r"(?i)\(?\s*\b(?:image|img|picture|photo|frame|view|camera)s?\s*(?:#|no\.?|number)?\s*\d+" + _LIST_TAIL
                          + r"\s*\)?")
_ORDINAL_VIEW_RE = re.compile(r"(?i)\b\d+(?:st|nd|rd|th)\s+(?:image|img|picture|photo|frame|view|camera)s?\b")
_TURN_REF_RE = re.compile(r"(?i)\b(?:turn|round)s?\s*(?:#|no\.?|number)?\s*" + _REF_NUMBER + _LIST_TAIL
                          + r"|\b(?:the\s+)?\d+(?:st|nd|rd|th)?\s+(?:turn|round)s?\b"
                          + r"|\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+(?:turn|round)s?\b")
# Counting answers: the word "turn" / "round" before ANY number is a turn reference, also before a number that goes on as a
# decimal or carries a unit. A count has neither, so such a number is never the answer: "3 after I turn 90 degrees" names
# 3, not 3 and 90. (Of a decimal the whole part is the reference: "turn 2.5" leaves ".5".) The further numbers of a
# reference list are whole numbers, as in ``_TURN_REF_RE``; the two patterns differ in the first number only.
_COUNT_TURN_REF_RE = re.compile(r"(?i)\b(?:turn|round)s?\s*(?:#|no\.?|number)?\s*\d+" + _LIST_TAIL
                                + r"|\b(?:the\s+)?\d+(?:st|nd|rd|th)?\s+(?:turn|round)s?\b"
                                + r"|\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+(?:turn|round)s?\b")
_WORD_NUMBERS = dict(OFFICIAL_NUM_MAPPING, none=0)                       # the official words (word-bounded here) plus "none"
_ORDINAL_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
                  "ninth": 9, "tenth": 10}
_WORD_NUMBER_RE = re.compile(r"(?i)(?<![A-Za-z])(" + "|".join(list(_WORD_NUMBERS) + list(_ORDINAL_WORDS)) + r")(?![A-Za-z])")
_DIGIT_COUNT_RE = re.compile(r"(?i)(?<![\w.])(-?)(" + _F + r")(?:st|nd|rd|th)?(?![A-Za-z0-9_])")


def _drop_percentages(s: str) -> str:
    """Delete the percentages of a number text, then drop its thousands separators."""
    return _THOUSANDS_RE.sub("", _PERCENT_RE.sub(" ", s))


def _ref_gap(m: "re.Match[str]") -> str:
    """What a deleted view / turn reference leaves behind: a blank -- or a separator when a tilde or "up to" follows the
    reference. These two signs continue no reference list, so the number after them stays in the text ("turn 3 ~ 45
    degrees" answers 45); the separator keeps that number from being joined, as the end of a range, with a number that
    stands BEFORE the reference ("2.4 m (images 6~10)" names 2.4 m, not the range "2.4 m ~10")."""
    return " | " if _AFTER_REF_RE.match(m.string, m.end()) else " "


def _prep_number_text(s: str, strip_turn_refs: bool, keep_percent: bool = False) -> str:
    """Text made ready for number reading: Unicode hyphens, dashes and the minus sign mapped to "-", TeX spacing / degree /
    percent / tilde commands resolved ("\\sim" -> "~"; also the blank and combining tilde that NFKC makes of the small tilde
    U+02DC), other TeX commands and braces removed, references to views ("image 5", "the 2nd frame") and -- with
    ``strip_turn_refs`` -- to turns ("turn 3", "the 3 turn", "third turn"; not the verb in "turn 90 degrees") deleted
    (``_ref_gap``), percentages deleted, thousands separators dropped. With ``keep_percent`` the last two steps are left
    to the caller (``_drop_percentages``), who looks for a range of percentages first (the Estimation reader) or deletes
    the turn references by its own rule first (the Counting reader)."""
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", re.sub(r"\\[,;:! ]", " ", s))     # TeX spacing; Unicode hyphens, dashes, minus sign
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "°", s)
    s = re.sub(r"\\(?:degree|circ)(?![A-Za-z])", "°", s)
    s = s.replace("\\%", "%")
    s = re.sub(r"\\(?:sim|thicksim|textasciitilde)(?![A-Za-z])", "~", s)       # the tilde of a range: "2\\sim3"
    s = s.replace(" \u0303", "~")                                              # the small tilde U+02DC after NFKC
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    s = re.sub(r"[{}$]", " ", s)
    s = _ORDINAL_VIEW_RE.sub(" ", _VIEW_REF_RE.sub(_ref_gap, s))
    if strip_turn_refs:
        s = _TURN_REF_RE.sub(_ref_gap, s)
    return s if keep_percent else _drop_percentages(s)


# Temporal-loc only: turn references that carry a digit ("turn 3", "turns 2 and 3", "the 3rd turn", "3 turn"); "turn2" / "T2"
# written without a blank; and the words "first" / "one" that are not themselves part of a turn reference.
_TURN_DIGIT_REF_RE = re.compile(r"(?i)\b(?:turn|round)s?\s*(?:#|no\.?|number)?\s*\d"
                                r"|(?<![\w.])\d+(?:st|nd|rd|th)?\s+(?:turn|round)s?\b")
_TURN_GLUED_RE = re.compile(r"(?i)\b(turn|round)(s?)(\d)")
_TURN_SHORT_RE = re.compile(r"(?<![A-Za-z0-9_.])[Tt](\d{1,2})(?!\w)(?!\.\d)")
_FIRST_ONE_RE = re.compile(r"(?i)(?<![A-Za-z])(?:first|one)(?![A-Za-z])")
# A joining word or sign next to such a word makes it a second turn ("turn 3 and the first", "the first, turn 3"): "and",
# "&", a comma, a semicolon, "then", "plus" / "+", "as well as", "along with", "together with"; "the", "also" and "in" may
# stand between the joiner and the word.
_JOINER = r"(?:[,;&+]|\b(?:and|then|plus|as\s+well\s+as|(?:along|together)\s+with)\b)"
_JOINER_BEFORE_RE = re.compile(r"(?i)" + _JOINER + r"(?:\s*\b(?:the|also|in)\b)*\s*\Z")
_JOINER_AFTER_RE = re.compile(r"(?i)\A\s*" + _JOINER)


def _prep_turn_text(s: str) -> str:
    """Temporal-loc answers: "turn2" / "T2" -> "turn 2"; and, when the text holds a turn reference with a digit, the words
    "first" and "one" outside a turn reference are blanked ("turn 2, when I first saw one" names turn 2 only; "the first
    turn" and "turn one" keep their value). The word keeps its value when it stands next to a joining word or sign -- "and",
    "&", a comma, a semicolon, "then", "plus", "as well as", "along / together with", before the word (also with "the" /
    "also" / "in" in between) or right after it -- because it then names a second turn: "turn 3 and the first", "the first
    and turn 3" and "turn 3, first" name two values. A text that offers alternatives ("or", "/") is left as it is, so "turn
    3 or the first" names two values as well."""
    s = _TURN_SHORT_RE.sub(r"turn \1", _TURN_GLUED_RE.sub(r"\1\2 \3", s))
    if not _TURN_DIGIT_REF_RE.search(s) or re.search(r"(?i)\bor\b|/", s):
        return s

    def _blank(m: "re.Match[str]") -> str:
        word = m.group(0).lower()
        before, after = s[:m.start()], s[m.end():]
        if word == "first" and re.match(r"\s+(?:turn|round)s?\b", after, re.IGNORECASE):
            return m.group(0)
        if word == "one" and re.search(r"(?i)\b(?:turn|round)s?\s+\Z", before):
            return m.group(0)
        if _JOINER_BEFORE_RE.search(before) or _JOINER_AFTER_RE.match(after):
            return m.group(0)                                           # a second turn next to a joining word or sign
        return " " * len(m.group(0))

    return _FIRST_ONE_RE.sub(_blank, s)


def _plain_float(text: str) -> Optional[float]:
    """The official reading: ``float(text)``; None when it raises."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _bare_number_lines(ans: str) -> List[float]:
    """The values of the lines of a multi-line answer that are numbers as they stand (``float(line)``)."""
    out: List[float] = []
    for ln in ans.splitlines():
        v = _plain_float(_strip_wrapping(ln)) if ln.strip() else None
        if v is not None and math.isfinite(v):
            out.append(v)
    return out


def _default_line(ans: str) -> Optional[str]:
    """The answer line of a text that did not pass through ``answer_text``: the text itself when it is one short line."""
    lines = [ln for ln in ans.splitlines() if ln.strip()]
    return ans.strip() if len(lines) == 1 and len(ans.strip()) <= ANSWER_LINE_MAX_CHARS else None


def parse_number(ans: str, line: Optional[str] = "") -> Tuple[Optional[float], str]:
    """The value of an Estimation answer -> (value or None, rule). ``line`` is the answer line of ``answer_text`` (default:
    ``ans`` itself when it is a single line). "float": the text is a number as it stands (the official reading);
    "float_line": exactly one value is given by lines of a multi-line answer that are numbers as they stand; otherwise, on the
    answer line only, view / turn references and percentages are deleted, "±" keeps the central value, a range ("2-3 m",
    "2~3 m", "between 2 and 3 meters", "1.4 to 1.5", "2 up to 3", "2 through 3", "2 -- 3", "2 → 3", "2 ... 3", "2 till 3";
    also with an approximation sign or word before the second number, "2 to about 3 m"; a range of percentages, "10-20%",
    is found before the percentages go) is deleted -- a range is a hedge, never a value -- and the line must name exactly
    one value: the value that carries a length or angle unit (converted to metres /
    degrees; "number_unit"; several unit-carrying values that agree within UNIT_AGREEMENT = 2 % of the first, "2.4 m (7.9
    ft)", are that first value), else the single number in it ("number"). Next to a deleted range only a unit-carrying
    value is read: a line that names nothing but a range, or a range and numbers without a unit ("2-3 m from the 2
    chairs"), -> "undecided_range". Several different values, or two numbers offered as alternatives ("1 or 2 meters"), ->
    "undecided"; no number -> "no_number"; nan / inf -> "non_finite"."""
    if not ans.strip():
        return None, "empty"
    v = _plain_float(ans.strip())
    if v is not None:
        return (v, "float") if math.isfinite(v) else (None, "non_finite")
    if line == "":
        line = _default_line(ans)
    bare = set(_bare_number_lines(ans)) if "\n" in ans.strip() else set()
    if len(bare) == 1:
        return bare.pop(), "float_line"
    if len(bare) > 1:
        return None, "undecided"
    if line is None:
        return None, "no_number"                                        # a multi-line passage without an answer line
    s = _prep_number_text(line, strip_turn_refs=True, keep_percent=True)
    s, percent_ranges = _PERCENT_RANGE_RE.subn(" ", s)                  # "10-20%": a range, found before the percentages go
    s = _drop_percentages(s)
    if _ALTERNATIVE_RE.search(s):
        return None, "undecided"                                        # "1 or 2 meters", "90 / 270"
    s = _PM_RE.sub(r"\1", s)
    had_range = bool(percent_ranges or _BETWEEN_RE.search(s) or _RANGE_RE.search(s))
    s = _RANGE_RE.sub(" ", _BETWEEN_RE.sub(" ", s))                     # a range is a hedge, not a value
    with_unit: List[float] = []
    every: List[float] = []
    for m in _NUMBER_RE.finditer(s):
        unit = m.group(3)
        if unit is None and m.end() < len(s) and (s[m.end()].isalpha() or s[m.end()] == "_"):
            continue                                                    # "3D", "2x": a number glued to a word is not a value
        value = float(m.group(1) + m.group(2))
        if unit is not None:
            value *= _UNIT_FACTORS[unit.lower()]
            with_unit.append(round(value, 9))
        every.append(round(value, 9))
    if with_unit and all(abs(v - with_unit[0]) <= UNIT_AGREEMENT * abs(with_unit[0]) for v in with_unit):
        return with_unit[0], "number_unit"                              # one value, possibly restated in another unit
    if had_range:                                                       # next to a range only a unit-carrying value is read
        return None, ("undecided" if with_unit else "undecided_range")
    if len(set(every)) == 1:
        return every[0], "number"
    return None, ("undecided" if every else "no_number")


def parse_count(ans: str, strip_turn_refs: bool, line: Optional[str] = "") -> Tuple[Optional[int], str]:
    """The integer of a Counting / Temporal-loc answer -> (value or None, rule). ``line`` is the answer line of
    ``answer_text`` (default: ``ans`` itself when it is a single line). "float": ``int(float(text))`` as the official code;
    "float_line": exactly one value is given by lines of a multi-line answer that are numbers as they stand; otherwise, on
    the answer line only, the integers named by digits ("3", "turn 3", "3rd"; decimals truncated as the official
    int(float())), by the words zero..ten / none and by ordinal words are collected ("integer") and the line must name
    exactly one value; several different values -> "undecided", none -> "no_number". ``strip_turn_refs`` (Counting) deletes
    turn references such as "seen in turn 2" first -- there the word "turn" / "round" before ANY number is a reference,
    also before a number that goes on as a decimal or carries a unit ("3 after I turn 90 degrees" answers 3;
    ``_COUNT_TURN_REF_RE``); view references and percentages are always deleted. Without
    ``strip_turn_refs`` (Temporal-loc) "turn2" / "T2" read as turn 2 and, when the line holds a turn reference with a digit,
    the words "first" and "one" outside a turn reference are not counted unless they stand next to a joining word or sign
    ("turn 3 and the first" names two turns; ``_prep_turn_text``)."""
    if not ans.strip():
        return None, "empty"
    v = _plain_float(ans.strip())
    if v is not None:
        return (int(v), "float") if math.isfinite(v) else (None, "non_finite")
    if line == "":
        line = _default_line(ans)
    bare = {int(x) for x in _bare_number_lines(ans)} if "\n" in ans.strip() else set()
    if len(bare) == 1:
        return bare.pop(), "float_line"
    if len(bare) > 1:
        return None, "undecided"
    if line is None:
        return None, "no_number"                                        # a multi-line passage without an answer line
    s = _prep_number_text(line, strip_turn_refs=False, keep_percent=True)
    if strip_turn_refs:
        s = _COUNT_TURN_REF_RE.sub(_ref_gap, s)                         # Counting: "turn" before any number is a reference
    s = _drop_percentages(s)
    if not strip_turn_refs:
        s = _prep_turn_text(s)
    values: List[int] = []
    for m in _DIGIT_COUNT_RE.finditer(s):
        values.append(int(float(m.group(1) + m.group(2))))
    for m in _WORD_NUMBER_RE.finditer(s):
        w = m.group(1).lower()
        values.append(_WORD_NUMBERS[w] if w in _WORD_NUMBERS else _ORDINAL_WORDS[w])
    if len(set(values)) == 1:
        return values[0], "integer"
    return None, ("undecided" if values else "no_number")


def score_answer(answer_kind: str, question_format: str, options: Sequence[str], gold: str, prediction: Any) -> Dict[str, Any]:
    """Score one prediction text against one question -> {"score", "parsed", "parsed_index", "parse_rule", "answer_source",
    "unparsed", "score_official", "lone_letter", "score_letters_unparsed", "abs_error", "answer_text"}. ``score`` is the
    official per-question score in [0, 1] with the declared guards (module docstring); ``score_official`` applies the
    official functions without them to the same extracted snippet (0 for an empty snippet, which the official script would
    drop from the denominator); ``lone_letter`` is True when the answer was read as an option letter (parse rule
    "option_letter": a lone letter, "option X" / "choice X" / "answer X", or one of them on the first or last line) and
    ``score_letters_unparsed`` is the score with such answers left unparsed (0 for them, ``score`` otherwise)."""
    ans, source, snippet, line = answer_text(prediction)
    out: Dict[str, Any] = {"score": 0.0, "parsed": "", "parsed_index": -1, "parse_rule": "empty", "answer_source": source,
                           "unparsed": True, "score_official": 0.0, "lone_letter": False, "score_letters_unparsed": 0.0,
                           "abs_error": None, "answer_text": ans}
    official_pred = official_process_answer(snippet) if snippet else ""
    if answer_kind == "option":
        gold_index = list(options).index(gold.replace('"', ""))
        if snippet:
            out["score_official"] = official_judgement(official_pred, gold, list(options))
        idx, rule = resolve_option(ans, options, line)
        out["parse_rule"] = rule
        if idx is not None:
            out.update(parsed=options[idx], parsed_index=idx, unparsed=False, score=1.0 if idx == gold_index else 0.0)
    elif answer_kind == "numeric":
        if snippet:
            out["score_official"] = official_estimation(official_pred, gold)
        value, rule = parse_number(ans, line)
        out["parse_rule"] = rule
        if value is not None:
            out.update(parsed=value, unparsed=False, score=official_estimation(value, gold), abs_error=abs(value - float(gold)))
    elif answer_kind == "count":
        if snippet:
            out["score_official"] = official_enumeration(official_pred, gold)
        count, rule = parse_count(ans, strip_turn_refs=(question_format == "Counting"), line=line)
        out["parse_rule"] = rule
        if count is not None:
            out.update(parsed=count, unparsed=False, score=float(count == int(gold)))
    else:
        raise ValueError(f"OST-Bench: unknown answer kind {answer_kind!r}")
    out["lone_letter"] = out["parse_rule"] == "option_letter"
    out["score_letters_unparsed"] = 0.0 if out["lone_letter"] else out["score"]
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 4. Frames, taxonomy, question text
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def turn_frame_positions(turn_counts: Sequence[int], k: int = MAX_FRAMES) -> List[int]:
    """Positions (into the concatenation of the images of turns 1..t, t = the question's turn) of the frames kept, in
    chronological order. ``turn_counts`` = images taken in turns 1..t. All images when there are at most k. Otherwise exactly
    k, chosen turn by turn:
      * the question's turn (the last one) keeps all its c images;
      * the other k - c slots are divided over the t - 1 earlier turns: q = (k - c) // (t - 1) each, and one more for the
        LATEST (k - c) % (t - 1) earlier turns;
      * an earlier turn of m images that keeps q < m of them keeps its positions round(i * (m - 1) / (q - 1)), i = 0..q-1
        (Python round), i.e. always its first and its last image.
    With k = 32: 7 turns of 5 -> 4,4,4,5,5,5,5 images per turn; 8 x 5 -> 3,4,4,4,4,4,4,5; 9 x 5 -> 3,3,3,3,3,4,4,4,5;
    10 x 5 -> 3,3,3,3,3,3,3,3,3,5; 9 x 4 -> 3,3,3,3,4,4,4,4,4. The list is fixed here, in the loader, so every consumer of
    the sample receives the same frames. ValueError when the rule cannot give every earlier turn two images or cannot fill
    the k slots (turns of unequal size; never the case in this benchmark: at most 10 turns of 4 or 5 images each)."""
    counts = [int(c) for c in turn_counts]
    n = sum(counts)
    if n <= k:
        return list(range(n))
    t, current = len(counts), counts[-1]
    if t < 2 or current > k:
        raise ValueError(f"OST-Bench: the question's turn alone has {current} images, more than the {k} frames allowed")
    quota, extra = divmod(k - current, t - 1)
    positions: List[int] = []
    start = 0
    for i, m in enumerate(counts[:-1]):
        q = quota + (1 if i >= (t - 1) - extra else 0)
        if q < 2:
            raise ValueError(f"OST-Bench: {t} turns leave fewer than two of the {k} frames for an earlier turn")
        kept = list(range(m)) if q >= m else [round(j * (m - 1) / (q - 1)) for j in range(q)]
        positions.extend(start + p for p in kept)
        start += m
    positions.extend(range(start, start + current))
    if len(positions) != k or len(set(positions)) != k:
        raise ValueError(f"OST-Bench: the turn-aware rule selected {len(positions)} frames instead of {k} for turns of "
                         f"{counts} images")
    return positions


def frames_bucket(n_seen: int) -> str:
    """Stratum of the number of frames observed up to the question's turn."""
    for bound, name in zip((8, 16, 24, 32), FRAME_BUCKETS):
        if n_seen <= bound:
            return name
    return FRAME_BUCKETS[-1]


def source_of(scan_id: str) -> str:
    """scannet / matterport3d / arkitscenes from the scan id's naming scheme; ValueError for an unknown scheme."""
    for name, pattern in _SOURCE_PATTERNS:
        if pattern.match(scan_id):
            return name
    raise ValueError(f"OST-Bench: scan id {scan_id!r} matches no known source naming scheme")


def parse_type(qtype: str) -> Dict[str, str]:
    """The official type string -> category, sub_category, question_format, subtype (merged), answer_kind."""
    m = _TYPE_RE.match(qtype)
    if not m or qtype not in TYPES:
        raise ValueError(f"OST-Bench: unknown question type {qtype!r}")
    category, aspect, fmt, _num = m.groups()
    return {"category": category, "sub_category": f"{category}-{aspect}", "question_format": fmt,
            "subtype": _LEAF_TO_MERGED.get(qtype, qtype), "answer_kind": KIND_OF_FORMAT[fmt]}


def _ordinal(k: int) -> str:
    if 10 <= k % 100 <= 20:
        return f"{k}th"
    return str(k) + {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")


def turn_layout(turn_counts: Sequence[int], positions: Sequence[int]) -> Tuple[List[str], List[int], List[int]]:
    """Which of the provided images belong to which turn -> (layout lines, turn id of every provided image, turns whose last
    image is not provided). ``turn_counts`` = images taken in turns 1..t; ``positions`` = 0-based positions (in the
    concatenation of those turns) of the provided images. Images are numbered from 1 in the order provided. A line reads
    "Turn 2: images 6-10", or, when the turn is shown in part, "Turn 2: images 4-6 (the 1st, 3rd and 5th of its 5 images)"."""
    lines: List[str] = []
    frame_turns: List[int] = []
    ends_dropped: List[int] = []
    start = shown = j = 0
    for turn, count in enumerate(turn_counts, 1):
        kept: List[int] = []
        while j < len(positions) and positions[j] < start + count:
            kept.append(positions[j] - start + 1)
            j += 1
        frame_turns.extend([turn] * len(kept))
        if not kept:
            lines.append(f"Turn {turn}: none of its {count} images is provided")
        else:
            first, last = shown + 1, shown + len(kept)
            line = f"Turn {turn}: image {first}" if first == last else f"Turn {turn}: images {first}-{last}"
            if len(kept) < count:
                names = [_ordinal(k) for k in kept]
                listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
                line += f" (the {listed} of its {count} images)"
            lines.append(line)
        if not kept or kept[-1] != count:
            ends_dropped.append(turn)
        shown += len(kept)
        start += count
    if j != len(positions):
        raise ValueError(f"OST-Bench: frame positions {list(positions)} exceed the {start} images of turns 1..{len(turn_counts)}")
    return lines, frame_turns, ends_dropped


def official_question_core(user_message: str) -> str:
    """The official ``user_message`` without its last sentence (the JSON answer-format request)."""
    core, n = _UM_JSON_RE.subn("", user_message)
    if n != 1:
        raise ValueError(f"OST-Bench: user_message does not end with the official JSON-format sentence: {user_message[-160:]!r}")
    return core.strip()


def render_question(system_prompt: str, turn_counts: Sequence[int], positions: Sequence[int], core: str) -> str:
    """The single-turn question text: the official system prompt, the turn layout of the provided images (numbered from 1),
    then the official user message of the question's turn (``core``). The wording of the layout block does not depend on who
    reads it; when not every image is provided it says that earlier turns may be shown in part and that the list tells which
    images are shown."""
    n_seen, n_shown = sum(turn_counts), len(positions)
    lines, _turns, _dropped = turn_layout(turn_counts, positions)
    if n_shown == n_seen:
        intro = (f"The turns up to the current one are given together in this single message. All {n_seen} images taken so far "
                 f"are provided in chronological order, numbered from 1:")
    else:
        intro = (f"The turns up to the current one are given together in this single message. {n_shown} of the {n_seen} images "
                 f"taken so far are provided in chronological order, numbered from 1. Earlier turns may be shown in part; the "
                 f"list says which images of each turn are shown:")
    return f"{system_prompt.strip()}\n\n{intro}\n" + "\n".join(lines) + f"\n\n{core}"


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 5. Priors / blind baselines (computed from samples, never from predictions)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def best_constant_mra(golds: Iterable[float]) -> Tuple[Optional[float], float]:
    """The constant answer that maximises the mean official Estimation score over ``golds``, and that mean. The objective is
    piecewise constant in the answer; it is evaluated at every gold value and at the midpoint between every pair of
    consecutive interval ends g * (1 -/+ (1 - c)), which covers every piece."""
    import numpy as np

    g = np.asarray(sorted(float(x) for x in golds), dtype=float)
    if g.size == 0:
        return None, 0.0
    thr = np.asarray([1 - (0.5 + 0.05 * i) for i in range(10)], dtype=float)
    ends = np.unique(np.concatenate([(g[:, None] * (1 - thr[None, :])).ravel(), (g[:, None] * (1 + thr[None, :])).ravel()]))
    cands = np.unique(np.concatenate([g, (ends[:-1] + ends[1:]) / 2.0]))
    best_value, best_count = None, -1
    for start in range(0, cands.size, 512):
        c = cands[start:start + 512]
        ratio = np.abs(g[None, :] - c[:, None]) / np.abs(g[None, :])
        counts = (ratio[:, :, None] < thr[None, None, :]).sum(axis=(1, 2))
        j = int(np.argmax(counts))
        if int(counts[j]) > best_count:
            best_count, best_value = int(counts[j]), float(c[j])
    return best_value, 0.1 * best_count / g.size


def blind_baselines(samples: Sequence[Any]) -> Dict[str, Any]:
    """Answer priors of a set of samples: per leaf type the uniform chance (option types), the majority gold text and gold
    position, the best constant integer (count types) or the best constant value under MRA (Estimation), ``blind_best`` = the
    best of them, and the official composites / the item mean of ``blind_best``."""
    per_type: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    for t in TYPES:
        items = [s for s in samples if s.question_type == t]
        if not items:
            continue
        kind = items[0].answer_kind
        n = len(items)
        entry: Dict[str, Any] = OrderedDict([("n", n), ("answer_kind", kind)])
        if kind == "option":
            idx = Counter(s.answer_index for s in items)
            texts = Counter(" ".join(_words(s.answer)) for s in items)
            best_i = min(idx, key=lambda k: (-idx[k], k))
            best_t = min(texts, key=lambda k: (-texts[k], k))
            entry.update([
                ("n_options", {str(k): v for k, v in sorted(Counter(s.n_options for s in items).items())}),
                ("chance", sum(1.0 / s.n_options for s in items) / n),
                ("gold_index_counts", {str(k): idx[k] for k in sorted(idx)}),
                ("majority_index", best_i), ("majority_index_share", idx[best_i] / n),
                ("first_option_share", idx.get(0, 0) / n),
                ("majority_text", best_t), ("majority_text_share", texts[best_t] / n), ("distinct_gold_texts", len(texts)),
            ])
            entry["blind_best"] = max(entry["majority_index_share"], entry["majority_text_share"])
            entry["blind_rule"] = ("majority gold text" if entry["majority_text_share"] >= entry["majority_index_share"]
                                   else "majority gold position")
        elif kind == "count":
            vals = Counter(int(s.answer) for s in items)
            best_v = min(vals, key=lambda k: (-vals[k], k))
            entry.update([("chance", None), ("gold_value_counts", {str(k): vals[k] for k in sorted(vals)}),
                          ("constant", best_v), ("constant_share", vals[best_v] / n),
                          ("blind_best", vals[best_v] / n), ("blind_rule", "constant integer")])
        else:
            golds = sorted(float(s.answer) for s in items)
            value, mra = best_constant_mra(golds)
            entry.update([("chance", None), ("gold_min", golds[0]), ("gold_median", golds[len(golds) // 2]),
                          ("gold_max", golds[-1]), ("constant", value), ("constant_mra", mra),
                          ("blind_best", mra), ("blind_rule", "constant value (best mean MRA)")])
        per_type[t] = entry
    full, overall, complete = collect_results({t: e["blind_best"] for t, e in per_type.items()})
    n_all = sum(e["n"] for e in per_type.values())
    option_n = sum(e["n"] for e in per_type.values() if e["answer_kind"] == "option")
    return OrderedDict([
        ("per_type", per_type),
        ("official_full", full), ("official_overall", overall), ("official_complete", complete),
        ("overall_official", overall.get("Overall")),
        ("overall_item_mean", (sum(e["n"] * e["blind_best"] for e in per_type.values()) / n_all) if n_all else None),
        ("chance_option_items", (sum(e["n"] * e["chance"] for e in per_type.values() if e["answer_kind"] == "option") / option_n)
         if option_n else None),
        ("n", n_all), ("n_option_items", option_n),
    ])


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 6. Sample / benchmark
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class OSTBenchSample(BaseBenchmarkSample):
    """One scored OST-Bench question (one turn of one scene). ``options`` holds the official option texts (the question text
    lists them; there is deliberately no ``choices`` attribute, so the entrypoints append no lettered lines); ``images`` are
    the frames observed up to the question's turn after the turn-aware 32-frame policy (``turn_frame_positions``)."""

    options: List[str] = field(default_factory=list)
    scene: str = ""                      # scan_id -- the cluster key
    source: str = ""                     # scannet | matterport3d | arkitscenes
    turn_id: int = 0                     # 1-based turn of the question
    n_turns_scene: int = 0               # turns of the whole scene (the system prompt's "a total of N turns")
    frames_per_turn: int = 0             # 4 or 5 (fixed per scene)
    category: str = ""                   # Agent_state | Agent_visible_info | Agent_object_spatial
    sub_category: str = ""               # e.g. Agent_object_spatial-direction
    question_format: str = ""            # Judgement | Estimation | Temporal-loc | Counting
    subtype: str = ""                    # official merged type (Judgement1-3 / Temporal-loc1-2 merged)
    answer_kind: str = ""                # option | numeric | count
    n_options: int = 0
    answer_index: int = -1               # position of the gold among the options (-1 for numeric / count)
    n_frames_seen: int = 0               # images observed up to and including the question's turn
    n_frames: int = 0                    # images provided (= min(32, n_frames_seen))
    subsampled: bool = False
    frames_bucket: str = ""
    frame_positions: List[int] = field(default_factory=list)   # 0-based positions of the provided images among those observed
    frame_turns: List[int] = field(default_factory=list)       # turn id of every provided image
    turn_ends_dropped: List[int] = field(default_factory=list)  # turns whose last image is not provided (always empty)
    ref_turn: int = 0                    # the turn the question names ("at the end of turn 3"), 0 when it names none
    ref_turn_end_dropped: bool = False   # that turn's last image is not among the provided images (always False)
    origin_question: str = ""
    official_user_message: str = ""
    _bench_ref: Any = field(default=None, repr=False)

    @property
    def frame_sizes(self) -> List[Tuple[int, int]]:
        """Native (width, height) of every provided image, read from the image headers (cached on the benchmark)."""
        if self._bench_ref is None:
            raise RuntimeError("OST-Bench sample without its benchmark: native sizes are unavailable")
        return self._bench_ref.native_sizes(self.images)

    @property
    def native_size(self) -> str:
        """The distinct native sizes of the provided images, e.g. "1296x968" or "192x256+256x192"."""
        return "+".join(f"{w}x{h}" for w, h in sorted(set(self.frame_sizes)))

    @property
    def short_edge(self) -> int:
        return min(min(w, h) for w, h in self.frame_sizes)

    @property
    def lowres(self) -> bool:
        """Native short edge below 480 px (any provided image)."""
        return self.short_edge < LOWRES_SHORT_EDGE

    @property
    def mixed_orientation(self) -> bool:
        """The provided images include both a portrait (height > width) and a landscape (width > height) frame."""
        sizes = self.frame_sizes
        return any(h > w for w, h in sizes) and any(w > h for w, h in sizes)


class OSTBench(BaseBenchmark):
    """OST-Bench loader (single-turn rendering, 32-frame policy) and official per-question scorer."""

    data_specific_prompt = ANSWER_PROMPT

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None, require_media: bool = True):
        self.require_media = require_media
        self.missing_media: List[str] = []
        self.n_rows = 0                    # rows of OST_bench.json (turns)
        self.n_no_question_turns = 0       # rows of type "None"
        self.scene_ids: List[str] = []     # every scene of the file, in file order (also those without a question)
        self._size_cache: Dict[str, Tuple[int, int]] = {}
        super().__init__(data_path, question_type)

    # ── native sizes ─────────────────────────────────────────────────────

    @staticmethod
    def _probe_size(path: str) -> Tuple[int, int]:
        from PIL import Image

        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])

    def native_sizes(self, paths: Sequence[str]) -> List[Tuple[int, int]]:
        """Native (width, height) of image files (header read only), cached; many uncached files are read with a small
        thread pool."""
        todo = [p for p in OrderedDict.fromkeys(paths) if p not in self._size_cache]
        if len(todo) > 64:
            with ThreadPoolExecutor(max_workers=SIZE_PROBE_WORKERS) as pool:
                for p, wh in zip(todo, pool.map(self._probe_size, todo, chunksize=32)):
                    self._size_cache[p] = wh
        else:
            for p in todo:
                self._size_cache[p] = self._probe_size(p)
        return [self._size_cache[p] for p in paths]

    def warm_sizes(self, samples: Optional[Sequence[OSTBenchSample]] = None) -> None:
        """Read the headers of every image of ``samples`` (default: the loaded samples) in one batch."""
        self.native_sizes([p for s in (self.data if samples is None else samples) for p in s.images])

    # ── loading ──────────────────────────────────────────────────────────

    def _wants(self, s: OSTBenchSample) -> bool:
        """question_type filter: an official leaf / merged type, a category, a sub-category, a question format, an answer
        kind or a source (case-insensitive)."""
        if not self.question_type_filter:
            return True
        wanted = {str(q).strip().lower() for q in self.question_type_filter}
        keys = {s.question_type, s.subtype, s.category, s.sub_category, s.question_format, s.answer_kind, s.source}
        return bool({k.lower() for k in keys} & wanted)

    def read_data(self) -> None:
        self.data_path = os.path.abspath(self.data_path)
        path = os.path.join(self.data_path, DATA_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"OST-Bench data not found: {path}; {DOWNLOAD_HINT}")
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        required = {"scan_id", "turn_id", "type", "new_observations", "origin_question", "option", "answer", "system_prompt",
                    "user_message"}
        scenes: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
        for i, row in enumerate(rows):
            if not required <= set(row):
                raise ValueError(f"OST-Bench: row {i} lacks the fields {sorted(required - set(row))}")
            scenes.setdefault(str(row["scan_id"]), []).append(row)
        self.n_rows = len(rows)
        self.scene_ids = list(scenes)
        image_root = os.path.join(self.data_path, IMAGE_DIR)
        if self.require_media and not os.path.isdir(image_root):
            raise FileNotFoundError(f"OST-Bench image directory not found: {image_root}; {DOWNLOAD_HINT}")

        seen_ids = set()
        missing: List[str] = []
        for scan_id, turns in scenes.items():
            if not re.fullmatch(r"[A-Za-z0-9_]+", scan_id):
                raise ValueError(f"OST-Bench: scan id {scan_id!r} is not filesystem-safe")
            source = source_of(scan_id)
            if [int(r["turn_id"]) for r in turns] != list(range(1, len(turns) + 1)):
                raise ValueError(f"OST-Bench: scene {scan_id} turns are not 1..{len(turns)} in order")
            system_prompt = str(turns[0]["system_prompt"])
            m = _SYSTEM_PROMPT_RE.search(system_prompt)
            if not m or int(m.group(1)) != len(turns) or any(str(r["system_prompt"]) != system_prompt for r in turns):
                raise ValueError(f"OST-Bench: scene {scan_id} has an unexpected or inconsistent system prompt")
            frames_per_turn = int(m.group(2))
            try:
                on_disk = set(os.listdir(os.path.join(image_root, scan_id)))
            except OSError:
                on_disk = set()
            observed: List[str] = []          # absolute paths of the images observed so far (shared by the scene's samples)
            turn_counts: List[int] = []
            for row in turns:
                turn_id = int(row["turn_id"])
                obs = [str(o) for o in row["new_observations"]]
                if len(obs) != frames_per_turn:
                    raise ValueError(f"OST-Bench: {scan_id} turn {turn_id} has {len(obs)} images, the system prompt says "
                                     f"{frames_per_turn}")
                for rel in obs:
                    folder, _, name = rel.partition("/")
                    if folder != scan_id or not name or "/" in name:
                        raise ValueError(f"OST-Bench: {scan_id} turn {turn_id} references an image outside its folder: {rel!r}")
                    if name not in on_disk:
                        missing.append(rel)
                    observed.append(os.path.join(image_root, scan_id, name))
                if len(set(observed)) != len(observed):
                    raise ValueError(f"OST-Bench: {scan_id} references an image twice (turn {turn_id})")
                turn_counts.append(len(obs))
                qtype = str(row["type"])
                if qtype == NO_QUESTION_TYPE:
                    self.n_no_question_turns += 1
                    continue
                sample = self._make_sample(row, scan_id, source, turn_id, len(turns), frames_per_turn, system_prompt,
                                           list(turn_counts), observed)
                if sample.sample_id in seen_ids:
                    raise ValueError(f"OST-Bench: duplicate sample id {sample.sample_id!r}")
                seen_ids.add(sample.sample_id)
                if self._wants(sample):
                    self.data.append(sample)

        self.missing_media = missing
        if missing:
            msg = (f"OST-Bench: {len(missing)} of the referenced images are missing under {image_root} (e.g. {missing[:3]}); "
                   f"{DOWNLOAD_HINT}")
            if self.require_media:
                raise FileNotFoundError(msg)
            print(f"[OSTBench] WARNING: {msg}")
        print(f"[OSTBench] Loaded {len(self.data)} scored questions ({len(seen_ids)} in the file, {self.n_no_question_turns} "
              f"turns without a question skipped) from {len(scenes)} scenes in {path}")

    def _make_sample(self, row: Dict[str, Any], scan_id: str, source: str, turn_id: int, n_turns: int, frames_per_turn: int,
                     system_prompt: str, turn_counts: List[int], observed: List[str]) -> OSTBenchSample:
        qtype = str(row["type"])
        tax = parse_type(qtype)
        kind = tax["answer_kind"]
        sid = f"{scan_id}_t{turn_id:02d}"
        origin = str(row["origin_question"])
        user_message = str(row["user_message"])
        head = _UM_HEAD.format(turn=turn_id, n=turn_counts[-1]) + origin + _UM_MID
        if not user_message.startswith(head):
            raise ValueError(f"OST-Bench: {sid} user_message does not follow the official template: {user_message[:200]!r}")
        core = official_question_core(user_message)
        options = [str(o) for o in (row["option"] or [])]
        answer = str(row["answer"])
        answer_index = -1
        if kind == "option":
            if len(options) < 2 or len({_squeeze(o) for o in options}) != len(options) or not all(_squeeze(o) for o in options):
                raise ValueError(f"OST-Bench: {sid} has fewer than two options or options that are not distinct: {options}")
            if options.count(answer.replace('"', "")) != 1:
                raise ValueError(f"OST-Bench: {sid} gold {answer!r} is not exactly one of its options {options}")
            answer_index = options.index(answer.replace('"', ""))
            if f"Please choose the answer from {options} based on history information." not in core:
                raise ValueError(f"OST-Bench: {sid} user_message does not list its options in the official form")
        else:
            if options:
                raise ValueError(f"OST-Bench: {sid} ({qtype}) is numeric but has options {options}")
            value = float(answer)
            if kind == "numeric" and not value > 0:
                raise ValueError(f"OST-Bench: {sid} Estimation gold {answer!r} is not positive")
            if kind == "count" and (value != int(value) or value < 0 or not re.fullmatch(r"\d+", answer)):
                raise ValueError(f"OST-Bench: {sid} count gold {answer!r} is not a non-negative integer")
            if tax["question_format"] == "Temporal-loc" and not 1 <= int(answer) <= turn_id:
                raise ValueError(f"OST-Bench: {sid} Temporal-loc gold {answer!r} is not a turn in 1..{turn_id}")
        n_seen = len(observed)
        if sum(turn_counts) != n_seen:
            raise ValueError(f"OST-Bench: {sid} observed {n_seen} images but its turns hold {sum(turn_counts)}")
        positions = turn_frame_positions(turn_counts, MAX_FRAMES)
        _lines, frame_turns, ends_dropped = turn_layout(turn_counts, positions)
        if ends_dropped or frame_turns.count(turn_id) != turn_counts[-1]:
            raise ValueError(f"OST-Bench: {sid} the frame rule dropped the last image of turns {ends_dropped} or thinned the "
                             f"question's turn (turns of {turn_counts} images, positions {positions})")
        ref = _REF_TURN_RE.search(origin)
        ref_turn = int(ref.group(1) or ref.group(2)) if ref else 0
        return OSTBenchSample(
            sample_id=sid,
            question=render_question(system_prompt, turn_counts, positions, core),
            question_type=qtype,
            images=[observed[p] for p in positions],
            answer=answer,
            options=options,
            scene=scan_id,
            source=source,
            turn_id=turn_id,
            n_turns_scene=n_turns,
            frames_per_turn=frames_per_turn,
            category=tax["category"],
            sub_category=tax["sub_category"],
            question_format=tax["question_format"],
            subtype=tax["subtype"],
            answer_kind=kind,
            n_options=len(options),
            answer_index=answer_index,
            n_frames_seen=n_seen,
            n_frames=len(positions),
            subsampled=len(positions) < n_seen,
            frames_bucket=frames_bucket(n_seen),
            frame_positions=positions,
            frame_turns=frame_turns,
            turn_ends_dropped=ends_dropped,
            ref_turn=ref_turn,
            ref_turn_end_dropped=bool(ref_turn and ref_turn in ends_dropped),
            origin_question=origin,
            official_user_message=user_message,
            _bench_ref=self,
        )

    # ── scoring ──────────────────────────────────────────────────────────

    def extract_answer(self, prediction: str) -> str:
        """The cleaned answer text of a model output (display / debugging; scoring goes through ``score_item``)."""
        return answer_text(prediction)[0]

    def score_item(self, sample: OSTBenchSample, prediction: Any) -> Dict[str, Any]:
        r = score_answer(sample.answer_kind, sample.question_format, sample.options, sample.answer, prediction)
        r["gold"] = sample.answer
        return r

    def evaluate_single(self, sample: BaseBenchmarkSample, prediction: str) -> Optional[float]:
        """The official per-question score in [0, 1] (Judgement / Counting / Temporal-loc: 0 or 1; Estimation: MRA)."""
        return self.score_item(sample, prediction)["score"]

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        """Official leaf-type means and composites, the item mean, strata tables, priors and detailed rows over self.data."""
        try:
            self.warm_sizes()
        except Exception as exc:  # noqa: BLE001 -- a size that cannot be read must not cost the scores of a finished run
            print(f"[OSTBench] WARNING: native sizes could not be read for every image ({type(exc).__name__}: {exc}); the "
                  f"affected rows carry native_size '' and lowres None")

        def _size_fields(sample: OSTBenchSample) -> Tuple[str, Optional[bool], Optional[bool]]:
            try:
                return sample.native_size, sample.lowres, sample.mixed_orientation
            except Exception:  # noqa: BLE001
                return "", None, None

        detailed: List[Dict[str, Any]] = []
        missing = 0
        for s in self.data:
            raw = get_prediction(predictions, s.sample_id, default=None)
            absent = raw is None
            if absent:
                missing += 1
                raw = ""
            r = self.score_item(s, raw)
            native_size, lowres, mixed = _size_fields(s)
            detailed.append({
                "sample_id": s.sample_id, "scene": s.scene, "source": s.source, "turn_id": s.turn_id,
                "question_type": s.question_type, "subtype": s.subtype, "category": s.category, "sub_category": s.sub_category,
                "question_format": s.question_format, "answer_kind": s.answer_kind, "n_options": s.n_options,
                "n_frames_seen": s.n_frames_seen, "n_frames": s.n_frames, "subsampled": s.subsampled,
                "frames_bucket": s.frames_bucket, "ref_turn": s.ref_turn, "ref_turn_end_dropped": s.ref_turn_end_dropped,
                "native_size": native_size, "lowres": lowres, "mixed_orientation": mixed,
                "gold": s.answer, "gold_index": s.answer_index,
                "parsed": r["parsed"], "parsed_index": r["parsed_index"], "parse_rule": r["parse_rule"],
                "answer_source": r["answer_source"], "unparsed": r["unparsed"], "missing": absent,
                "score": r["score"], "score_official": r["score_official"],
                "lone_letter": r["lone_letter"], "score_letters_unparsed": r["score_letters_unparsed"],
                "abs_error": r["abs_error"],
                "prediction": raw,
            })

        def _mean(xs: List[float]) -> Optional[float]:
            return (sum(xs) / len(xs)) if xs else None

        def _table(key: str, order: Sequence[Any]) -> "OrderedDict[str, Dict[str, Any]]":
            groups: Dict[Any, List[Dict[str, Any]]] = {}
            for d in detailed:
                groups.setdefault(d[key], []).append(d)
            keys = [k for k in order if k in groups] + sorted((k for k in groups if k not in order), key=str)
            return OrderedDict((str(k), {
                "score": _mean([d["score"] for d in groups[k]]), "n": len(groups[k]),
                "unparsed": sum(1 for d in groups[k] if d["unparsed"]), "missing": sum(1 for d in groups[k] if d["missing"]),
                "score_official": _mean([d["score_official"] for d in groups[k]]),
            }) for k in keys)

        def _composites(field_name: str, zero_rules: Sequence[str] = ()) -> Tuple[Dict[str, Any], Dict[str, Any], bool, Any]:
            vals: Dict[str, List[float]] = {}
            for d in detailed:
                v = 0.0 if d["parse_rule"] in zero_rules else d[field_name]
                vals.setdefault(d["question_type"], []).append(v)
            full, overall, complete = collect_results({t: sum(v) / len(v) for t, v in vals.items()})
            return full, overall, complete, _mean([x for v in vals.values() for x in v])

        per_type = _table("question_type", TYPES)
        full, overall, complete, item_mean = _composites("score")
        _f2, overall_unguarded, _c2, item_mean_unguarded = _composites("score_official")
        lcs_rules = ("lcs_fallback",)
        _f3, overall_no_lcs, _c3, item_mean_no_lcs = _composites("score", zero_rules=lcs_rules)
        lcs_rows = [d for d in detailed if d["parse_rule"] in lcs_rules]
        _f4, overall_no_letter, _c4, item_mean_no_letter = _composites("score_letters_unparsed")
        letter_rows = [d for d in detailed if d["lone_letter"]]
        same_orientation = [d for d in detailed if d["mixed_orientation"] is False]
        priors = blind_baselines(self.data)
        for t, st in per_type.items():
            p = priors["per_type"].get(t, {})
            st.update(answer_kind=p.get("answer_kind"), chance=p.get("chance"), blind_best=p.get("blind_best"),
                      blind_rule=p.get("blind_rule"))

        n = len(detailed)
        results: Dict[str, Any] = {
            "total_samples": n,
            "n_items": n,
            "n_scenes": len({d["scene"] for d in detailed}),
            "overall_accuracy": item_mean if item_mean is not None else 0.0,       # alias of overall_item_mean for generic tooling
            "overall_item_mean": item_mean if item_mean is not None else 0.0,
            "overall_official": overall.get("Overall"),
            "official_complete": complete,           # all 20 leaf types present -> the composites are the official formulas
            "primary_metric": "item-level paired difference of `score` (overall_item_mean); overall_official is the "
                              "leaderboard composite",
            "overall_aggregation": ("score = official per-question score (Judgement: option match 0/1; Estimation: MRA; Counting / "
                                    "Temporal-loc: exact integer 0/1) with the declared guards; overall_item_mean = plain mean of "
                                    "the item scores; official = collect_results of the official evaluator on the leaf-type means "
                                    "(Overall = mean of the eight category-by-format cells); a composite over a cohort that lacks a "
                                    "leaf type is the mean of the components that exist (official_complete = False)"),
            "missing_predictions": missing,                                         # ids absent from the prediction dict (scored 0)
            "unparsed_predictions": sum(1 for d in detailed if d["unparsed"]),      # incl. empty / missing predictions
            "unparsed_by_kind": {k: sum(1 for d in detailed if d["unparsed"] and d["answer_kind"] == k) for k in ANSWER_KINDS},
            "parse_rule_counts": dict(sorted(Counter(d["parse_rule"] for d in detailed).items())),
            "answer_source_counts": dict(sorted(Counter(d["answer_source"] for d in detailed).items())),
            "official": {"full": full, "overall": overall},
            "leaderboard": OrderedDict((k, overall.get(k)) for k in LEADERBOARD_COLUMNS),
            "per_type": per_type,
            "per_subtype": OrderedDict((k, {"official": v, "n": sum(1 for d in detailed if d["subtype"] == k)})
                                       for k, v in full.items() if v is not None),
            "per_category": _table("category", CATEGORIES),
            "per_sub_category": _table("sub_category", SUB_CATEGORIES),
            "per_format": _table("question_format", FORMATS),
            "per_answer_kind": _table("answer_kind", ANSWER_KINDS),
            "per_source": _table("source", SOURCES),
            "per_frames_bucket": _table("frames_bucket", FRAME_BUCKETS),
            "per_turn": _table("turn_id", list(range(1, 11))),
            "per_subsampled": _table("subsampled", [False, True]),
            "per_lowres": _table("lowres", [False, True]),
            "per_mixed_orientation": _table("mixed_orientation", [False, True]),
            "native_size_counts": dict(sorted(Counter(d["native_size"] for d in detailed).items())),
            "lowres_items": sum(1 for d in detailed if d["lowres"]),
            "mixed_orientation_items": sum(1 for d in detailed if d["mixed_orientation"]),
            "size_probe_failures": sum(1 for d in detailed if d["lowres"] is None),
            "turn_end_dropped_items": sum(1 for s in self.data if s.turn_ends_dropped),     # 0 by construction of the frame rule
            "ref_turn_end_dropped_items": sum(1 for d in detailed if d["ref_turn_end_dropped"]),   # 0 likewise
            "fractional_score_items": sum(1 for d in detailed if d["answer_kind"] == "numeric"),   # Estimation: score in {0, 0.1, .., 1}
            "lone_letter_rows": len(letter_rows),
            "sensitivity_official_unguarded": {
                "overall_official": overall_unguarded.get("Overall"), "overall_item_mean": item_mean_unguarded,
                "rows_differing": sum(1 for d in detailed if d["score"] != d["score_official"]),
                "note": "the official functions (process_answer, LCS argmax, float(), enumeration) on the same extracted "
                        "snippet, without the guards or the tolerant number reading; an empty snippet scores 0",
            },
            "sensitivity_no_lcs_fallback": {
                "overall_official": overall_no_lcs.get("Overall"), "overall_item_mean": item_mean_no_lcs,
                "lcs_fallback_rows": len(lcs_rows), "lcs_fallback_credited": sum(1 for d in lcs_rows if d["score"] > 0),
                "note": "Judgement answers resolved only by the LCS fallback scored 0",
            },
            "sensitivity_letters_unparsed": {
                "overall_official": overall_no_letter.get("Overall"), "overall_item_mean": item_mean_no_letter,
                "lone_letter_rows": len(letter_rows), "lone_letter_credited": sum(1 for d in letter_rows if d["score"] > 0),
                "note": "answers read as an option letter (parse_rule option_letter, row flag lone_letter: a lone letter, "
                        "'option X' / 'choice X' / 'answer X', or one of them on the first or last line) scored 0 (row field "
                        "score_letters_unparsed)",
            },
            "sensitivity_no_mixed_orientation": {
                "n_items": len(same_orientation), "dropped_items": n - len(same_orientation),
                "overall_item_mean": _mean([d["score"] for d in same_orientation]),
                "note": "item mean over the rows whose frames do not mix portrait and landscape (row flag mixed_orientation is "
                        "False); rows whose sizes could not be read are dropped as well",
            },
            # Uniform chance over the option-kind items ONLY. It is not a chance level for overall_item_mean (numeric and count
            # items have no uniform chance); the floor of the item mean is blind_baselines["overall_item_mean"].
            "chance_uniform_option_items_only": priors["chance_option_items"],
            "blind_baselines": priors,
            "detailed_results": detailed,
        }
        if output_dir:
            write_results_summary(output_dir, results)
            write_json(os.path.join(output_dir, "results_details.json"), detailed)
        self.pretty_print_results(results)
        return results

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        def _pct(v: Optional[float]) -> str:
            return "  n/a" if v is None else f"{100 * v:5.1f}"

        pri = results.get("blind_baselines", {})
        print(f"\n{'=' * 100}")
        print("OST-Bench results (single-turn rendering; official per-question scores)")
        print(f"{'=' * 100}")
        print(f"Items: {results['total_samples']}  scenes: {results.get('n_scenes')}  item mean: {_pct(results['overall_item_mean'])}  "
              f"official Overall: {_pct(results.get('overall_official'))}"
              f"{'' if results.get('official_complete') else ' (incomplete: some leaf types absent)'}  "
              f"[blind best: item {_pct(pri.get('overall_item_mean'))}, Overall {_pct(pri.get('overall_official'))}]")
        print(f"unparsed: {results['unparsed_predictions']} {results.get('unparsed_by_kind')}  missing: "
              f"{results['missing_predictions']}  lowres items: {results.get('lowres_items')}  "
              f"mixed-orientation items: {results.get('mixed_orientation_items')}  "
              f"LCS-fallback rows: {results['sensitivity_no_lcs_fallback']['lcs_fallback_rows']}  "
              f"lone-letter rows: {results['sensitivity_letters_unparsed']['lone_letter_rows']} "
              f"(item mean without them: {_pct(results['sensitivity_letters_unparsed']['overall_item_mean'])})  "
              f"unguarded-official item mean: {_pct(results['sensitivity_official_unguarded']['overall_item_mean'])}")
        board = results.get("leaderboard", {})
        print("\nOfficial composites:  " + "  ".join(f"{k} {_pct(v)}" for k, v in board.items()))
        print(f"\n{'Leaf type':<46s} {'score':>6s} {'n':>5s} {'unpar':>5s} {'chance':>6s} {'blind':>6s}")
        print(f"{'-' * 46} {'-' * 6} {'-' * 5} {'-' * 5} {'-' * 6} {'-' * 6}")
        for name, st in results.get("per_type", {}).items():
            print(f"{name:<46s} {_pct(st['score']):>6s} {st['n']:>5d} {st['unparsed']:>5d} {_pct(st.get('chance')):>6s} "
                  f"{_pct(st.get('blind_best')):>6s}")
        for title, key in (("Source", "per_source"), ("Answer kind", "per_answer_kind"), ("Frames seen", "per_frames_bucket"),
                           ("Low resolution", "per_lowres")):
            table = results.get(key, {})
            if not table:
                continue
            print(f"\n{title:<20s} {'score':>6s} {'n':>5s} {'unpar':>5s}")
            print(f"{'-' * 20} {'-' * 6} {'-' * 5} {'-' * 5}")
            for name, st in table.items():
                print(f"{name:<20s} {_pct(st['score']):>6s} {st['n']:>5d} {st['unparsed']:>5d}")
        print(f"{'=' * 100}\n")
