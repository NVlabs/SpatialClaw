"""Point-Bench (the static benchmark of PointArena; Cheng, Duan et al., arXiv 2505.09990) -- loader and point-in-mask scorer.

Point-Bench is language-guided pointing on single images: 982 image-query pairs in five categories, each with ONE binary
target mask (the union of every target region) drawn by the annotators with SAM / a 50x50 grid.

    category (dataset label)   n    what the query asks                                              points scored
    affordable  (Affordance)   198  the part / tool that affords an action ("the handle to pick up the mug")   first
    spatial     (Spatial)      195  a target given by a spatial relation ("the left die")                      first
    reasoning   (Reasoning)    193  a target that needs inference ("the tool used for cutting wood")           first
    steerable   (Steerable)    200  a target defined relative to a reference point that the PROMPT gives       first
    counting    (Counting)     196  every instance ("all the chickens"); ``count`` 1-69 (median 2)             all

Data layout (``data/Point-Bench/``, HF ``PointArena/pointarena-data``, no licence stated on the dataset page):
    data.json                               982 rows: image_filename, user_input (the query, always "Point to ..."), category,
                                            mask_filename, timestamp, and ``count`` on the 196 counting rows only
    pixmo_metadata.csv                      278 rows: image_filename, image_url, label, points (one {"x", "y"} in PERCENT of the
                                            image width / height); it covers all 200 steerable images (and 78 others, unused)
    selected_images/<category>/<image>      982 images (JPEG 751, PNG 139, WebP 76, MPO 16), 300x225 .. 8688x5792 px, 606
                                            distinct sizes; 169 have a native short edge below 480 px
    selected_masks/<category>/<stem>_mask.png   8-bit single-channel masks, values {0, 255}; 0.02 % .. 76 % of the image
                                            (median 3.4 %)
Release defects handled by rule, not per item: (1) three items ship a mask whose size differs from the image (two steerable
items share one 887x856 ``image_mask.png``; one counting item) -- they stay in the 982, are scored exactly as the official code
would score them (see "Scoring") and carry ``mask_size_mismatch`` so a sensitivity can drop them; (2) one image is used by two
queries under two file names (byte-identical files) -- ``image_cluster`` groups them.

Sample. sample_id = "<category>_<row>" with the 0-based row of data.json, four digits ("spatial_0000"): unique, stable for the
pinned data.json (sha256 in ``DATA_JSON_SHA256``; the loader RAISES on any other file, because the ids are row numbers) and
filesystem-safe (40 file names hold spaces, two steerable images share a stem). question = the query verbatim; for a steerable
item whose image has a reference point in pixmo_metadata.csv the official extra lines follow on a new line (see "Reference
point"). question_type = category. images = [the one image], native size (the harness resizes later). No ``choices``.
answer = "<mask>". Extra fields: category, row, query, n_targets (``count`` for counting items, else 1 = the official default),
is_counting, size / native_width / native_height, lowres (native short edge < 480 px), image_cluster, mask_size_mismatch,
reference_points_original / _shown, reference_in_view (this arm) and reference_in_views (per grid, the same in every loader).

Prompt. ``data_specific_prompt`` is the pointing suite's answer-format convention (the RoboPoint suffix) with
the one-point-per-target clause this benchmark's rule needs: a list of tuples, coordinates between 0 and 1 of the image. The
official per-model prompts (pixel coordinates plus the image size for API models, Qwen XML, Molmo "pointing:") are not used: both
arms see a resized image, so pixel coordinates of the original file would name the wrong frame.

Reference point (steerable). The official evaluator appends, for a steerable image listed in pixmo_metadata.csv,
"The image contains an existing original point at pixel coordinates: [x, y].\\nThe query refers to this existing point." with
x, y in pixels of the ORIGINAL file, and does not draw the point. Here the same two lines give the point in normalized
coordinates of the image THIS ARM IS SHOWN -- the CSV percent point -> original pixels (x% * W / 100, the official conversion)
-> the arm's centre crop (``crosspointbench.shown_frame`` for the loader's grid) -> fractions of the crop, three decimals --
i.e. the convention the answer is asked in. The text therefore differs between the arms by the crop only, in 160 of the 200
questions (against the fractions of the uncropped file: at most 0.017 on the Pi3 grid; median 0.003 and 90th percentile 0.064
on the DA3 grid, more on a few tall screenshots). 12 reference points lie outside the agent's crop; the stated coordinate is
then below 0 or above 1 and ``reference_in_view`` is False.

Frames. One image per item, passed at native size; both entrypoints keep it (1 <= 32 frames), so both arms see the same file,
each after its own harness resize (no-tool arm: Pi3 grid; agent arm: DA3 grid; 768-px long edge; smaller images are upscaled).
Images are opened by PIL without EXIF transposition by both arms; the masks are in that same stored frame.

Scorer frame, one loader per arm. The scorer maps every answer back through the image ONE arm was shown, and the steerable
question text is written in that frame too, so a loader belongs to one arm. ``PointBench.__init__`` reads
``SPATIAL_AGENT_SHOWN_GRID`` and ``SPATIAL_AGENT_POINT_COORD_FORMAT`` and RAISES unless both are set explicitly and form one
of the two declared pairs (``ARM_FRAMES``):
    no-tool arm   SPATIAL_AGENT_SHOWN_GRID=pi3   SPATIAL_AGENT_POINT_COORD_FORMAT=relative_1000    integers = 0-1000 grid of the shown image
    agent arm     SPATIAL_AGENT_SHOWN_GRID=da3   SPATIAL_AGENT_POINT_COORD_FORMAT=absolute_shown   integers = pixels of the shown image
There is no default: with the convention missing, integer answers would silently be read as pixels of the original file, and
with the wrong grid every answer is shifted by the difference of the two crops. The pair is captured at construction and
nothing in this module depends on the environment afterwards, so two loaders built under the two pairs score side by side in
one process (re-scoring both arms needs exactly that). The pair is written into the results summary (``scorer_arm``,
``shown_grid``, ``coord_format``) and into every detailed row.

Coordinates. A predicted pair (x, y) is read as
  * normalized coordinates of the SHOWN image when both values lie in [0, 1] (the pointing suite's rule, ``pointing_common``);
  * normalized coordinates BEYOND the crop when both absolute values are at most 3 and at least one value is not a whole number
    (so it was written with a decimal point): (1.2, 0.5) is a point 20 % of the frame width to the right of the shown image --
    the answer of a model that extrapolates to a target its crop cut off -- not the pixel (1, 0) (``is_normalized``,
    ``NORMALIZED_REACH``); whole-number pairs such as (2, 1) stay integers;
  * otherwise by the arm's integer convention (above).
Every point is then mapped to pixels of the ORIGINAL image by the exact inverse of the arm's crop + resize
(``to_original_frame``: the suite's ``points_to_original`` with the loader's grid, the same linear map extended beyond the
crop) before the mask lookup. Molmo-style XML (``<point x=".." y="..">``) is percent of the shown image; an XML answer that
holds a value above 100 cannot be percent and is read, all its pairs, by the arm's integer convention.

Reading the answer (``read_answer``; built to give the same points from the agent's raw final answer and from what the
baseline entrypoint hands over, ``cot_baseline._extract_boxed(text)`` = the text between the first ``\\boxed{`` and the LAST
"}" of the reply; the two declared exceptions are under "Limits of the two-path agreement"):
  0. an outer box that wraps the whole answer (the box opened by the first ``\\boxed{`` is closed by the last "}" of the text,
     and no "}" is unmatched) is taken off first, repeatedly -- exactly what the baseline's strip returns for such a text, so
     both paths continue from the same string (``peel_wrappers``);
  1. the answer text is the LAST ``\\boxed{}`` that holds a point. A box opens with ``\\boxed{`` spelled exactly as the
     baseline's strip spells it; ``\\boxed {`` with whitespace before the brace is not a box on either path (the strip does
     not see it), its content is read as part of the text around it. Boxes are found brace-balanced (the box helpers of
     embspatial.py / sawbench.py / mvrobobench.py, with that opener); a text with an unmatched "}" is read as the remnant
     the baseline's greedy strip leaves of a multi-box reply (the part before that brace is its first box, a trailing
     unterminated ``\\boxed{`` its last; a reply cut inside a box keeps what that strip keeps); nested boxes are opened,
     empty ones ignored; a text with boxes but no point in any of them is unparsed; a text without boxes -- the agent's
     plain answer, or a baseline reply that never boxed -- is read whole;
  2. NFKC, U+2212 -> "-", TeX text wrappers (``\\text{..}`` ..), sizing and spacing commands and math delimiters are removed;
     a run of more than 64 whitespace characters becomes one;
  3. a square-bracket list that is nothing but the bare pair ``[0, 1]`` is a range note ("normalized to [0, 1]"), not a point:
     it is removed from the answer text ("list" as in step 4: a ``[0, 1]`` joined to a neighbouring list is not one, see
     "Known limits of the reading");
  4. inside the answer text the answer is the last square-bracket list that holds a tuple ``(x, y)`` or a JSON / XML point
     (a pair that is the value of a "point" / "point_2d" key is a JSON point); when no list holds one, the last list that
     holds a bare pair ``[x, y]`` (so "[(0.25, 0.5)]. Image size: [768, 512]." reads the tuple). Lists separated only by
     commas, semicolons or whitespace are one list; an unterminated trailing "[" counts; an answer text without such a
     list gives every point it holds. Rule names: ``<where>:<how>:<notation>`` (boxed
     / boxed_fragment / brace_remnant / plain; list / all; tuple / json / xml), ``unparsed`` or ``unparsed:degenerate``.
     Steps 0-4 are a declared addition to the suite's parser (``pointing_common.parse_points`` stays the only point parser),
     needed because this benchmark's rule depends on the ORDER and NUMBER of points and its steerable prompt itself contains
     a coordinate pair: a reply that restates the reference point, lists candidates, or revises an earlier box must not have
     those scored. Kept per row for sensitivities and hand reading: every point of the answer text without the list choice
     (``score_all_points`` / ``n_points_all``), the last instead of the first point of an unbracketed answer
     (``score_last_point``), the number of lists that hold a point (``n_point_lists`` / ``several_lists``: an answer split
     over several lists -- "[(a)] and [(b)]" -- keeps the last-list reading and is only flagged) and whether the tuple
     preference changed the reading (``list_preferred``).
  Bounds (``DegenerateReply``). A reply beyond a bound is unparsed (``unparsed:degenerate``) instead of raising or stalling:
  boxes nested more than ``MAX_BOX_DEPTH`` = 32 deep (outer wrappers of step 0 do not count); an answer text of more than
  ``MAX_ANSWER_CHARS`` = 400,000 characters (without the whitespace around it); TeX wrappers nested more than
  ``MAX_TEX_DEPTH`` = 32 deep; a run of more than ``MAX_DIGIT_RUN`` = 64 digits; more than ``MAX_BOX_TOKENS`` = 64 leftover
  ``\\boxed`` tokens or ``MAX_JSON_OPENERS`` = 256 "[{" openers in an answer text. The reply as a whole has no length bound:
  the work on it is linear in its length. The bounds lie far above what a model reply holds in practice (tens of thousands of
  characters, no box inside a box, digit runs below 20).
  The bounds are tested on the answer text, which is the same string on both paths, with ONE declared exception: the box
  depth of a reply whose first ``\\boxed{`` is never closed (a reply cut inside its outermost box) and which the baseline's
  strip changes (a "}" follows that opener). Step 0 takes off complete outer boxes only, so on the raw path the open box
  stays and counts as a nesting level; the strip removes it together with the last "}" of the reply. The baseline path
  therefore counts one box level less -- and does not count at all the boxes that have become wrappers of the stripped
  text -- so a reply at one level beyond the bound is read on the baseline path only: 33 openers followed by 32 "}" are
  ``unparsed:degenerate`` as a raw reply and are read once stripped (32 openers with 31 "}" are read on both paths, 34
  with 33 on neither; when a later box follows them the strip leaves complete wrappers and the baseline path reads the
  reply at any depth). The difference needs at least 33 ``\\boxed{`` openers in one reply.

Scoring (port of ``model_evaluator.py`` / ``molmo_evaluator.py``: ``evaluate_model``, ``load_mask``, ``is_point_in_mask``):
  * no point returned -> failure;
  * every category except counting: only the FIRST point is kept;
  * counting: the number of points must equal ``count``, otherwise failure;
  * success iff EVERY kept point lies on the mask: pixel (int(x), int(y)) (truncation) inside the image and mask value > 127.
    The mask is the union of all targets: the rule does not ask that each instance receives a point (two points on one
    instance pass), and no per-instance masks ship.
  * a kept point inside the image but outside a smaller, mis-sized mask fails (the official lookup raises there and the item is
    recorded as a failure).
  Aggregation: the official code prints one success rate over all items (micro) -> ``overall_accuracy``; the mean of the five
  category accuracies (the form of the paper's table) is ``category_mean_accuracy``; the categories hold 193-200 items, so the
  two differ by a few tenths of a point at most.
Declared deviations: the answer format and coordinate frame (above); the reference point restated in the shown frame; the
answer reading (steps 0-4, the bounds, normalized pairs beyond the crop, XML above 100); no model-specific output parsers.
Known limits of the reading: code left inside an answer ("(round(0.755, 4), round(0.6, 4))") is read by the suite's tuple
pattern as it stands; a bare pair without brackets ("0.25, 0.5") is unparsed; a final answer written as a bare pair after a
tuple list reads the tuple list; a whole-number pair written with decimal points ("(2.0, 1.0)") is read as integers (the
test is on the value: the parser hands on numbers, not their spelling); a bare ``[0, 1]`` that only whitespace, a comma or
a semicolon separates from a list of bare pairs is part of that list (step 4) and is read as the point (0, 1) instead of
being removed as a range note ("Normalized to [0, 1]\\n[0.25, 0.5]" reads (0, 1), then (0.25, 0.5)); a tuple, an
object with "x" / "y" keys or an XML point that stands outside every square-bracket list loses against a bare bracket
pair anywhere in the same answer text ("(0.25, 0.5). Image size: [768, 512]." reads (768, 512); the tuple is still what
``score_all_points`` scores). All of these are the same on both paths. One more is not: a stray "}" in the prose BEFORE
the first box makes a raw text indistinguishable from the baseline's remnant of a two-box reply (the prose before it is
then read as a first box).
Limits of the two-path agreement. A raw reply and its stripped form are read alike outside two declared classes.
(1) The remnant class (``in_remnant_class``): the raw reply BOTH holds a "}" that closes nothing (brace-balanced scan from
its start) AND is changed by the baseline's strip (it holds ``\\boxed{`` and its last "}" lies beyond the first character
after that opener). Such a reply has the shape of what the strip leaves of a multi-box reply and is read as one, while the
baseline path strips it once more and reads what is left; the two readings can then differ. The limit is the price of
reading the last box of a reply with three or more boxes on both paths: the remnant of
"\\boxed{a} .. \\boxed{b} .. \\boxed{c}" is "a} .. \\boxed{b} .. \\boxed{c", which must read c, and the same string as a
raw reply reaches the baseline path as "b".
(2) The box-depth class of "Bounds": the first ``\\boxed{`` of the reply is never closed and the strip changes the reply.
A reply of this class can be beyond ``MAX_BOX_DEPTH`` on the raw path (``unparsed:degenerate``) and within it once
stripped; in every other respect the class is read alike on both paths.

Metrics (``evaluate``): overall_accuracy, category_mean_accuracy, per_category / per_n_targets / per_area_tercile / per_lowres /
per_target_view / per_mask_size_mismatch tables (accuracy, correct, total, chance, centre), ``cohorts`` (the same figures for
hires = native short edge >= 480 px, lowres, hires_fullview and hires_valid_mask), missing / unparsed / degenerate counts,
counting diagnostics, the sensitivities, and the blind priors for the loaded items in this arm's frame: ``chance_accuracy`` =
mean probability that ONE uniformly random point of the shown image passes (visible mask area / shown area for single-target
items, 0 for counting items with count >= 2) and ``centre_point_accuracy`` (the point (0.5, 0.5)). ``detailed_results`` rows
carry sample_id, score, parse_rule, parsed, every stratum field, ``image_cluster`` (the cluster key), lowres / hires /
hires_fullview, the loader's scorer_arm / shown_grid / coord_format, and the reading diagnostics. Row fields that depend on
the loader's arm: reference_in_view, chance_p, centre_hit (and the scores); target_view, mask_visible_<grid>,
reference_in_view_<grid>, hires and hires_fullview are the same in both arms' rows.

Reference: https://github.com/pointarena/pointarena ; https://pointarena.github.io ; HF PointArena/pointarena-data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from spatial_agent.evals.base import BaseBenchmark, BaseBenchmarkSample
from spatial_agent.evals.crosspointbench import COORD_FORMAT_ENV, SHOWN_GRID_ENV, SHOWN_GRIDS, shown_frame
from spatial_agent.evals.pointing_common import parse_points, points_to_original
from spatial_agent.evals.scoring import get_prediction, write_json, write_results_summary

Point = Tuple[float, float]

DATA_FILE = "data.json"
POINTS_FILE = "pixmo_metadata.csv"
IMAGE_DIR = "selected_images"
MASK_DIR = "selected_masks"
DATA_JSON_SHA256 = "eb747f8f9c6d1d880cb29a6c341d9854bcbc9a29d329f04503474cfb7b3bfdfa"   # the release the sample ids are pinned to

CATEGORIES = ["affordable", "spatial", "reasoning", "steerable", "counting"]            # dataset labels, the paper's column order
CATEGORY_NAMES = {"affordable": "Affordance", "spatial": "Spatial", "reasoning": "Reasoning", "steerable": "Steerable",
                  "counting": "Counting"}
COUNTING = "counting"
STEERABLE = "steerable"
MASK_THRESHOLD = 127                 # official load_mask: mask value > 127
LOWRES_SHORT_EDGE = 480              # lowres = native short edge below this many pixels; hires = at or above
AREA_TERCILE_BOUNDS = (0.0125, 0.0785)   # mask area / image area: small < 1.25 % <= medium < 7.85 % <= large (326 / 327 / 329 items)
AREA_TERCILES = ["small", "medium", "large"]
N_TARGET_BINS = ["1", "2", "3", "4-5", "6-10", "11+"]
TARGET_VIEWS = ["full_both", "cropped"]
COHORTS = ["hires", "lowres", "hires_fullview", "hires_valid_mask"]

# The two declared (shown grid, integer convention) pairs. A loader is built for exactly one of them (see "Scorer frame").
ARM_FRAMES: Dict[str, Tuple[str, str]] = {"no_tool": ("pi3", "relative_1000"), "agent": ("da3", "absolute_shown")}

NORMALIZED_REACH = 3.0               # a pair with a fractional value and both |values| <= this is normalized, also beyond the crop

# Bounds of the answer reading (see "Bounds"): beyond any of them a reply is unparsed, never an exception or a stall.
MAX_BOX_DEPTH = 32                   # nested \boxed{} levels below the outer wrappers
MAX_ANSWER_CHARS = 400_000           # characters of one answer text (a box's content, or an unboxed reply)
MAX_TEX_DEPTH = 32                   # nested \text{..}-style wrappers
MAX_DIGIT_RUN = 64                   # consecutive digits
MAX_BOX_TOKENS = 64                  # \boxed tokens left inside one answer text
MAX_JSON_OPENERS = 256               # "[{" openers inside one answer text
MAX_BLANK_RUN = 64                   # longer whitespace runs are collapsed to one character (not a bound: the reply stays readable)
DEGENERATE_RULE = "unparsed:degenerate"

ANSWER_PROMPT = (
    "Your answer should be formatted as a list of tuples, i.e. [(x1, y1), (x2, y2), ...], where each tuple contains the x and y "
    "coordinates of one point: exactly one point for a single target, or exactly one point on each instance when the instruction "
    "asks for all instances. The coordinates should be between 0 and 1, indicating the normalized pixel locations of the points "
    "in the image."
)
# The official extra lines of a steerable item ("... existing original point at pixel coordinates: [x, y].\nThe query refers to
# this existing point."), with the point in normalized coordinates of the shown image instead of pixels of the original file.
REFERENCE_TEMPLATE = (
    "The image contains an existing original point at normalized coordinates {coords}, where (0, 0) is the top-left corner and "
    "(1, 1) the bottom-right corner of the image.\nThe query refers to this existing point."
)


# ── scorer frame ─────────────────────────────────────────────────────────────

def arm_frame_from_env() -> Tuple[str, str, str]:
    """(arm, shown grid, integer convention) from the environment. ValueError unless both variables are set explicitly and
    form one of the declared pairs of ``ARM_FRAMES`` -- there is no default (see "Scorer frame" in the module docstring)."""
    legal = " or ".join(f"{SHOWN_GRID_ENV}={g} with {COORD_FORMAT_ENV}={f} ({arm.replace('_', '-')} arm)" for arm, (g, f) in ARM_FRAMES.items())
    grid, fmt = os.environ.get(SHOWN_GRID_ENV), os.environ.get(COORD_FORMAT_ENV)
    missing = [name for name, value in ((SHOWN_GRID_ENV, grid), (COORD_FORMAT_ENV, fmt)) if value is None]
    if missing:
        raise ValueError(
            f"Point-Bench: {' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set. The scorer maps every answer back "
            f"through the image one arm was shown, so {SHOWN_GRID_ENV} and {COORD_FORMAT_ENV} must both be set explicitly, to one of "
            f"the declared pairs: {legal}. Build one loader per arm.")
    pair = (str(grid).strip().lower(), str(fmt).strip().lower())
    for arm, declared in ARM_FRAMES.items():
        if pair == declared:
            return arm, pair[0], pair[1]
    raise ValueError(
        f"Point-Bench: {SHOWN_GRID_ENV}={grid!r} with {COORD_FORMAT_ENV}={fmt!r} is not a declared pair. Legal: {legal}. "
        f"Build one loader per arm.")


def is_normalized(x: float, y: float) -> bool:
    """A pair is in normalized coordinates of the shown image when both values lie in [0, 1] (the pointing suite's rule), or
    when both absolute values are at most ``NORMALIZED_REACH`` and at least one of them is not a whole number: such a pair
    was written with a decimal point and names a location beyond the crop, not an integer pixel or grid cell."""
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return True
    if not (abs(x) <= NORMALIZED_REACH and abs(y) <= NORMALIZED_REACH):      # also False for nan / inf
        return False
    return x != math.floor(x) or y != math.floor(y)


def to_original_frame(points: Sequence[Point], fmt: str, width: int, height: int, grid: str) -> List[Point]:
    """Parsed points -> pixels of the original image for the arm that was shown ``grid`` and writes integers as ``fmt``: the
    pointing suite's ``points_to_original`` (pairs in [0, 1] are normalized, the others follow ``fmt``), except that a
    normalized pair beyond the crop (``is_normalized``) goes through the same linear map as one inside it."""
    out = points_to_original(list(points), fmt, width, height, grid=grid)
    x0, y0, cw, ch, sw, sh = shown_frame(width, height, grid=grid)
    for i, (x, y) in enumerate(points):
        if is_normalized(x, y) and not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            px, py = x * sw, y * sh
            out[i] = (x0 + px * cw / sw, y0 + py * ch / sh)
    return out


# ── reading the answer ───────────────────────────────────────────────────────

class DegenerateReply(Exception):
    """An answer text beyond one of the reading bounds; ``read_answer`` turns it into an unparsed reply."""


_TEX_WRAP_RE = re.compile(
    r"\\(?:text|textbf|textit|textrm|texttt|textsf|mathrm|mathbf|mathit|mathsf|mathtt|operatorname)\s*\{([^{}]*)\}")
_TEX_SIZING_RE = re.compile(r"\\(?:left|right|[bB]igg?[lrm]?)(?![A-Za-z])")
_TEX_SPACE_RE = re.compile(r"\\[,;:!> ]|\\q?quad(?![A-Za-z])|~")
_TEX_DELIMS = (("\\(", "("), ("\\)", ")"), ("\\[", "["), ("\\]", "]"), ("\\{", "{"), ("\\}", "}"), ("$", ""))
_CHAR_NORMALISE = str.maketrans({"\u2212": "-", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00a0": " "})
_EMPTY_BOX_RE = re.compile(r"\\boxed\s*\{\s*\}|\\boxed\s*\{\s*\Z")
_BASELINE_OPEN = "\\boxed{"                                  # cot_baseline._extract_boxed strips r"\\boxed\{(.+)\}" (DOTALL, greedy)
# A box opens with exactly the spelling that strip recognises. With "\boxed {" accepted as well, a reply that mixes the two
# spellings would show the raw path a box the baseline path never sees (the strip starts at the first "\boxed{").
_BOXED_OPEN_RE = re.compile(re.escape(_BASELINE_OPEN))
_BLANK_RUN_RE = re.compile(r"\s{%d,}" % (MAX_BLANK_RUN + 1))
_DIGIT_RUN_RE = re.compile(r"\d{%d,}" % (MAX_DIGIT_RUN + 1))
_JSON_OPENER_RE = re.compile(r"\[\s*\{")
_PAREN_PAIR_RE = re.compile(r"\(\s*[-+]?\d+\.?\d*\s*,\s*[-+]?\d+\.?\d*\s*\)")      # the suite's tuple pattern "(x, y)"
_RANGE_NOTE_RE = re.compile(r"\[\s*0(?:\.0*)?\s*,\s*1(?:\.0*)?\s*\]")               # the bare pair [0, 1]
_JSON_POINT_KEY_RE = re.compile(r'"(?:point_2d|point)"\s*:\s*\Z')                # ... directly before a pair: a JSON point


# The two helpers below are the shared ones of embspatial.py / sawbench.py / mvrobobench.py, copied verbatim; only the opener
# pattern they use (``_BOXED_OPEN_RE``, above) is narrower here.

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


def baseline_strip(text: str) -> str:
    """What the no-tool entrypoint hands to the scorer for the reply ``text`` (``cot_baseline._extract_boxed``): the text
    between the first ``\\boxed{`` and the LAST "}" of the reply, whitespace-stripped, when at least one character lies
    between them; otherwise ``text`` itself. The result of its pattern ``\\boxed{(.+)}`` (greedy, DOTALL), found on indices
    in linear time."""
    p = text.find(_BASELINE_OPEN)
    q = text.rfind("}")
    if p < 0 or q < p + len(_BASELINE_OPEN) + 1:
        return text
    return text[p + len(_BASELINE_OPEN):q].strip()


def in_remnant_class(text: str) -> bool:
    """True for a reply of the remnant class (module docstring, "Limits of the two-path agreement", class 1): it holds a
    "}" that closes nothing AND the baseline's strip changes it. Every other reply is read alike raw and stripped, except
    for the box-depth class named there (class 2: the first ``\\boxed{`` is never closed and the box depth is beyond
    the bound on the raw path only). Meant for the model's own reply text (before any strip), of either arm."""
    return _unmatched_close(text) >= 0 and baseline_strip(text) != text


def peel_wrappers(text: str) -> Tuple[str, int]:
    """(text without its outer wrapper boxes, number of wrappers removed). A wrapper is a box that holds the whole answer:
    the text has no unmatched "}", and the box opened by its first ``\\boxed{`` is closed by its last "}". Its content
    (whitespace-stripped) is exactly what the baseline entrypoint's strip (``\\boxed{(.+)}``, greedy) returns for such a
    text, so after this step a raw reply and its stripped form are the same string and everything that follows -- the
    reading and its bounds -- is the same on both paths by construction. Repeated for wrappers inside wrappers; one pass
    over the text, whatever the depth. An outer box that is never closed is NOT a wrapper: it stays in the text, where
    ``answer_boxes`` counts it as a nesting level, while the baseline's strip removes it (module docstring, "Bounds")."""
    if _BASELINE_OPEN not in text:
        return text, 0
    closes: Dict[int, int] = {}
    stack: List[int] = []
    for i, ch in enumerate(text):
        if ch == "{":
            stack.append(i)
        elif ch == "}":
            if not stack:
                return text, 0                    # an unmatched "}": the remnant rule of answer_boxes decides
            closes[stack.pop()] = i
    lo, hi, peeled = 0, len(text), 0
    while True:
        p = text.find(_BASELINE_OPEN, lo, hi)
        if p < 0:
            break
        q = text.rfind("}", p + len(_BASELINE_OPEN) + 1, hi)      # the strip needs at least one character inside the box
        if q < 0 or closes.get(p + len(_BASELINE_OPEN) - 1) != q:
            break
        lo, hi, peeled = p + len(_BASELINE_OPEN), q, peeled + 1
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi - 1].isspace():
            hi -= 1
    return (text[lo:hi], peeled) if peeled else (text, 0)


def answer_boxes(text: str, _depth: int = 0) -> List[Tuple[str, str]]:
    """(content, kind) of the answer boxes of ``text`` in reading order; [] when it has none. The rule is built so that a
    raw reply and what ``cot_baseline._extract_boxed`` makes of it (greedy: from the first ``\\boxed{`` to the last "}" of
    the reply) yield the same boxes:

    * a text with an unmatched "}" is such a remnant ("\\boxed{a} .. \\boxed{b}" has become "a} .. \\boxed{b"): the text
      before that brace is the first box (kind "brace_remnant"), followed by every box after it, a trailing unterminated one
      included (kind "boxed_fragment");
    * otherwise the complete top-level boxes (kind "boxed"), and a trailing unterminated box -- a reply cut inside a box --
      as far as the greedy strip keeps it: up to its last "}" when it holds one, not at all when it holds none and a
      complete box precedes it, whole when it is the reply's only box and holds no "}" (the strip then leaves the reply as
      it is);
    * a box that holds boxes itself is replaced by those (nested boxes); empty and blank boxes are not answer boxes, and a
      box's own text goes through ``unboxed_text`` like a text without boxes.

    Raises ``DegenerateReply`` for boxes nested more than ``MAX_BOX_DEPTH`` deep (``_depth`` counts the levels; a box that
    is never closed counts like a complete one, so an open outer box, which the baseline's strip removes, makes the
    bound bite one level earlier on the raw path -- module docstring, "Bounds")."""
    if _depth > MAX_BOX_DEPTH:
        raise DegenerateReply(f"boxes nested more than {MAX_BOX_DEPTH} deep")

    def expand(content: str, kind: str) -> List[Tuple[str, str]]:
        inner = answer_boxes(content, _depth + 1)
        if inner:
            return inner
        leaf = unboxed_text(content)
        return [(leaf, kind)] if leaf.strip() else []

    out: List[Tuple[str, str]] = []
    cut = _unmatched_close(text)
    if cut >= 0:
        out += expand(text[:cut], "brace_remnant")
        for _a, _b, content, complete in _boxed_spans(text[cut + 1:]):
            out += expand(content, "boxed" if complete else "boxed_fragment")
        return out
    spans = _boxed_spans(text)
    for _a, _b, content, complete in spans:
        if complete:
            out += expand(content, "boxed")
            continue
        last_close = content.rfind("}")
        if last_close >= 0:
            out += expand(content[:last_close], "boxed_fragment")
        elif len(spans) == 1:
            out += expand(content, "boxed_fragment")
    return out


def unboxed_text(text: str) -> str:
    """The text that is read when ``text`` has no answer box. Normally ``text`` itself. The baseline entrypoint's strip
    (``\\boxed{(.+)}``, greedy) can still bite on such a text -- an empty ``\\boxed{}`` followed by any later "}" makes it keep
    only what lies between the two -- so the same strip is applied here until it no longer matches: the raw reply and its
    stripped form then end at the same string. (The strip keeps the text between the first ``\\boxed{`` and the last "}"
    when at least one character lies between them, whitespace-stripped; done here on indices, in one pass.)"""
    lo, hi = 0, len(text)
    stripped = False
    while True:
        p = text.find(_BASELINE_OPEN, lo, hi)
        if p < 0:
            break
        q = text.rfind("}", p + len(_BASELINE_OPEN) + 1, hi)
        if q < 0:
            break
        lo, hi, stripped = p + len(_BASELINE_OPEN), q, True
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi - 1].isspace():
            hi -= 1
    return text[lo:hi] if stripped else text


def _collapse_blank_runs(s: str) -> str:
    return _BLANK_RUN_RE.sub(lambda m: "\n" if "\n" in m.group(0) else " ", s)


def normalise_answer(text: str) -> str:
    """NFKC and the TeX clutter that can sit around or inside a coordinate list: ``\\text{..}`` wrappers (innermost first),
    ``\\left`` / ``\\right`` / ``\\big``, spacing commands, math delimiters, empty boxes; whitespace runs longer than
    ``MAX_BLANK_RUN`` become one character. "\\left(0.3,\\ 0.5\\right)" -> "(0.3,  0.5)".
    Raises ``DegenerateReply`` when the text is beyond a reading bound (length, wrapper depth, digit run, leftover box
    tokens, "[{" openers) -- the cases in which the point parser's patterns would need more than linear time."""
    if len(text) > MAX_ANSWER_CHARS:
        raise DegenerateReply(f"answer text longer than {MAX_ANSWER_CHARS} characters")
    s = unicodedata.normalize("NFKC", text).translate(_CHAR_NORMALISE)
    if len(s) > MAX_ANSWER_CHARS:
        raise DegenerateReply(f"answer text longer than {MAX_ANSWER_CHARS} characters")
    s = _collapse_blank_runs(s)
    s = _EMPTY_BOX_RE.sub(" ", s)
    for _ in range(MAX_TEX_DEPTH):
        s, n = _TEX_WRAP_RE.subn(r"\1", s)
        if not n:
            break
    else:
        if _TEX_WRAP_RE.search(s):
            raise DegenerateReply(f"TeX wrappers nested more than {MAX_TEX_DEPTH} deep")
    s = _TEX_SIZING_RE.sub("", s)
    s = _TEX_SPACE_RE.sub(" ", s)
    for a, b in _TEX_DELIMS:
        s = s.replace(a, b)
    s = _collapse_blank_runs(s)
    if _DIGIT_RUN_RE.search(s):
        raise DegenerateReply(f"a run of more than {MAX_DIGIT_RUN} digits")
    if s.count("\\boxed") > MAX_BOX_TOKENS:
        raise DegenerateReply(f"more than {MAX_BOX_TOKENS} box tokens in one answer text")
    if s.count("[") > MAX_JSON_OPENERS and len(_JSON_OPENER_RE.findall(s)) > MAX_JSON_OPENERS:
        raise DegenerateReply(f"more than {MAX_JSON_OPENERS} '[{{' openers in one answer text")
    return s


def bracket_runs(text: str) -> List[Tuple[int, int]]:
    """(start, end) of the square-bracket lists of ``text`` in order. A list is a top-level ``[...]`` span (brackets
    balanced to any depth; a closing bracket that opens nothing is ignored; a trailing unterminated "[" spans to the end of
    the text -- a reply cut inside its list); spans separated by nothing but commas, semicolons and whitespace are ONE
    list, so an answer written as "[0.1, 0.2], [0.3, 0.4]" or with one bracketed point per line stays whole."""
    spans: List[Tuple[int, int]] = []
    depth, start = 0, -1
    for i, ch in enumerate(text):
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]" and depth:
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1))
                start = -1
    if depth and start >= 0:
        spans.append((start, len(text)))
    runs: List[Tuple[int, int]] = []
    for a, b in spans:
        if runs and not text[runs[-1][1]:a].strip(" \t\r\n,;"):
            runs[-1] = (runs[-1][0], b)
        else:
            runs.append((a, b))
    return runs


def bracket_lists(text: str) -> List[str]:
    """The square-bracket lists of ``text`` in order (``bracket_runs`` as strings)."""
    return [text[a:b] for a, b in bracket_runs(text)]


def _parse(text: str) -> Tuple[List[Point], str]:
    """``pointing_common.parse_points`` plus the unit of XML answers: the suite reads XML values as percent (0-100 -> 0-1);
    an XML answer that holds a value above 100 cannot be percent and is handed on in its written units, to be read by the
    arm's integer convention like any integer pair."""
    points, notation = parse_points(text)
    if notation == "xml" and points:
        written = [(round(x * 100.0, 9), round(y * 100.0, 9)) for x, y in points]
        if any(abs(v) > 100.0 for pair in written for v in pair):
            points = written
    return points, notation


def _empty_reading(rule: str = "unparsed") -> Dict[str, Any]:
    return {"points": [], "rule": rule, "everything": [], "where": "", "how": "", "notation": "", "n_point_lists": 0,
            "list_preferred": False, "range_notes": 0}


def _read(text: str) -> Dict[str, Any]:
    text, peeled = peel_wrappers(text)
    boxes = answer_boxes(text)
    candidates = list(reversed(boxes)) if boxes else [(unboxed_text(text), "boxed" if peeled else "plain")]
    for content, where in candidates:
        # Whitespace around an answer text is not part of it: the baseline's strip removes it at the ends of what it keeps, so
        # the bounds (and the reading) are applied to the stripped text on both paths.
        t = normalise_answer(content.strip())
        runs = bracket_runs(t)
        notes = [(a, b) for a, b in runs if _RANGE_NOTE_RE.fullmatch(t, a, b)]
        if notes:                                                    # range notes are not points: blank them out
            parts, pos = [], 0
            for a, b in notes:
                parts += [t[pos:a], " " * (b - a)]
                pos = b
            t = "".join(parts) + t[pos:]
            dropped = set(notes)
            runs = [r for r in runs if r not in dropped]
        everything, notation = _parse(t)
        if not everything:
            continue
        last_any: Optional[Tuple[List[Point], str, int]] = None      # the last list that holds any point (points, notation, position)
        last_strong: Optional[Tuple[List[Point], str, int]] = None   # the last list that holds a tuple or a JSON / XML point
        n_lists = 0
        for k in range(len(runs) - 1, -1, -1):
            a, b = runs[k]
            span = t[a:b]
            pts, kind = _parse(span)
            if not pts:
                continue
            n_lists += 1
            if last_any is None:
                last_any = (pts, kind, k)
            if last_strong is None and (kind != "tuple" or _PAREN_PAIR_RE.search(span)
                                        or _JSON_POINT_KEY_RE.search(t, max(0, a - 48), a)):
                last_strong = (pts, kind, k)
        chosen = last_strong or last_any
        out = _empty_reading()
        out.update({"everything": everything, "where": where, "n_point_lists": n_lists, "range_notes": len(notes)})
        if chosen is not None:
            out.update({"points": chosen[0], "how": "list", "notation": chosen[1], "list_preferred": chosen[2] != last_any[2]})
        else:
            out.update({"points": everything, "how": "all", "notation": notation})
        out["rule"] = f"{where}:{out['how']}:{out['notation']}"
        return out
    return _empty_reading()


def read_answer(prediction: str) -> Dict[str, Any]:
    """Model text -> the reading: ``points`` (the answer), ``rule``, ``everything`` (every point of the answer text, i.e.
    without the list choice), ``where`` / ``how`` / ``notation`` (the parts of the rule), ``n_point_lists`` (square-bracket
    lists of the answer text that hold a point), ``list_preferred`` (a list with a tuple or JSON point was chosen although
    a later list holds a bare pair) and ``range_notes`` (bare ``[0, 1]`` lists removed).

    The answer text is the LAST box that holds a point (``peel_wrappers``, ``answer_boxes``); a text with boxes but no
    point in any of them has no answer; a text without boxes is read whole (``unboxed_text``). Inside the answer text the
    answer is the last square-bracket list that holds a tuple or JSON / XML point, else the last one that holds a bare
    pair (``bracket_runs``), else every point of it. Rule = "<where>:<how>:<notation>": where = boxed / boxed_fragment /
    brace_remnant / plain, how = list / all, notation = ``parse_points``' kind (tuple / json / xml); or "unparsed"; or
    "unparsed:degenerate" for a reply beyond a reading bound (never an exception)."""
    if not prediction:
        return _empty_reading()
    try:
        return _read(str(prediction))
    except (DegenerateReply, RecursionError, OverflowError):      # the last two cannot occur within the bounds; a safety net
        return _empty_reading(DEGENERATE_RULE)


def read_points(prediction: str) -> Tuple[List[Point], str, List[Point]]:
    """(answer points, rule, every point of the answer text) -- the core of ``read_answer``."""
    r = read_answer(prediction)
    return r["points"], r["rule"], r["everything"]


# ── masks ────────────────────────────────────────────────────────────────────

def load_binary_mask(path: str) -> np.ndarray:
    """Official ``load_mask``: grayscale value > 127; for a multi-channel file any channel > 127."""
    with Image.open(path) as im:
        arr = np.array(im)
    if arr.ndim == 2:
        return arr > MASK_THRESHOLD
    if arr.ndim == 3:
        return np.any(arr > MASK_THRESHOLD, axis=2)
    raise ValueError(f"Point-Bench: unexpected mask shape {arr.shape} in {path}")


def encode_mask(binary: np.ndarray) -> Dict[str, Any]:
    """Run-length form of a binary mask (row-major): the flat indices at which the value changes and the first value. The 982
    masks hold 3.3 gigapixels (up to 8688x5792); kept as arrays they would need gigabytes, as run starts a few megabytes."""
    flat = binary.ravel()
    changes = (np.flatnonzero(flat[1:] != flat[:-1]) + 1).astype(np.int64)
    return {"h": int(binary.shape[0]), "w": int(binary.shape[1]), "first": bool(flat[0]) if flat.size else False, "changes": changes}


def mask_value(enc: Dict[str, Any], xi: int, yi: int) -> bool:
    """Value of the encoded mask at pixel (xi, yi); the caller guarantees 0 <= xi < w, 0 <= yi < h."""
    n = int(np.searchsorted(enc["changes"], yi * enc["w"] + xi, side="right"))
    return bool(enc["first"]) ^ bool(n & 1)


def point_hit(enc: Dict[str, Any], x: float, y: float, width: int, height: int) -> bool:
    """Official ``is_point_in_mask`` on the ORIGINAL frame: pixel (int(x), int(y)) (truncation) must lie inside the image
    (``width`` x ``height``) and on the mask. A pixel inside the image but beyond a smaller, mis-sized mask is a miss (the
    official lookup raises IndexError there and the item is recorded as a failure); non-finite coordinates are misses."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    xi, yi = int(x), int(y)
    if yi < 0 or yi >= height or xi < 0 or xi >= width:
        return False
    if yi >= enc["h"] or xi >= enc["w"]:
        return False
    return mask_value(enc, xi, yi)


def area_tercile(frac: float) -> str:
    return AREA_TERCILES[0] if frac < AREA_TERCILE_BOUNDS[0] else AREA_TERCILES[1] if frac < AREA_TERCILE_BOUNDS[1] else AREA_TERCILES[2]


def n_targets_bin(n: int) -> str:
    return "1" if n <= 1 else "2" if n == 2 else "3" if n == 3 else "4-5" if n <= 5 else "6-10" if n <= 10 else "11+"


def reference_sentence(points_norm: Sequence[Point]) -> str:
    """The two official reference lines for a steerable item, with the point(s) in normalized coordinates (three decimals)."""
    coords = ", ".join(f"({round(x, 3) + 0.0:.3f}, {round(y, 3) + 0.0:.3f})" for x, y in points_norm)
    return REFERENCE_TEMPLATE.format(coords=coords)


# ── sample ───────────────────────────────────────────────────────────────────

@dataclass
class PointBenchSample(BaseBenchmarkSample):
    """One Point-Bench image-query pair. No ``choices``: the entrypoints append nothing but ``data_specific_prompt``."""

    category: str = ""                 # affordable | spatial | reasoning | steerable | counting  (== question_type)
    row: int = -1                      # 0-based row of data.json
    query: str = ""                    # data.json user_input, verbatim
    image_filename: str = ""
    mask_path: str = ""
    size: Tuple[int, int] = (0, 0)     # native (width, height) of the image file as PIL opens it (no EXIF transposition)
    native_width: int = 0
    native_height: int = 0
    lowres: bool = False               # native short edge < 480 px
    n_targets: int = 1                 # data.json count (counting items); 1 otherwise (the official default)
    is_counting: bool = False
    image_cluster: str = ""            # sample_id of the first item that uses the same image file (itself when unshared)
    mask_size_mismatch: bool = False   # the shipped mask's size differs from the image's
    reference_points_original: List[Point] = field(default_factory=list)   # steerable: the CSV point(s) in original pixels
    reference_points_shown: List[Point] = field(default_factory=list)      # ... in normalized coordinates of this arm's image
    reference_in_view: Optional[bool] = None   # steerable: every reference point lies inside this arm's crop; None otherwise
    reference_in_views: Dict[str, bool] = field(default_factory=dict)      # steerable: the same per grid (independent of the arm)


class PointBench(BaseBenchmark):
    """Point-Bench loader and scorer (official point-in-mask rule; one loader per arm, see "Scorer frame")."""

    data_specific_prompt = ANSWER_PROMPT

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None):
        # Captured here, once: the image this arm was shown and the convention of its integer answers. Raises without a
        # declared pair; nothing below reads the environment again.
        self.scorer_arm, self.shown_grid, self.coord_format = arm_frame_from_env()
        self._mask_cache: Dict[str, Dict[str, Any]] = {}
        self.data_json_sha256 = ""
        self.skipped_rows: List[int] = []
        super().__init__(data_path, question_type)

    # ── loading ──────────────────────────────────────────────────────────

    def _wants(self, category: str) -> bool:
        if not self.question_type_filter:
            return True
        wanted = {str(q).strip().lower() for q in self.question_type_filter}
        return bool({category.lower(), CATEGORY_NAMES[category].lower()} & wanted)

    def _reference_map(self) -> Dict[str, List[Point]]:
        """image_filename -> [(x %, y %)] from pixmo_metadata.csv, read as the official evaluators do (rows with points)."""
        path = os.path.join(self.data_path, POINTS_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Point-Bench reference-point file not found: {path} (needed by the steerable category)")
        out: Dict[str, List[Point]] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("points") and r["points"] != "[]":
                    out[r["image_filename"]] = [(float(p["x"]), float(p["y"])) for p in json.loads(r["points"])]
        return out

    def read_data(self) -> None:
        self.data_path = os.path.abspath(self.data_path)
        path = os.path.join(self.data_path, DATA_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Point-Bench data not found: {path}. Download HF PointArena/pointarena-data (data.json, "
                                    f"pixmo_metadata.csv, selected_images.zip, selected_masks.zip unpacked) into {self.data_path}/")
        with open(path, "rb") as f:
            payload = f.read()
        self.data_json_sha256 = hashlib.sha256(payload).hexdigest()
        if self.data_json_sha256 != DATA_JSON_SHA256:
            raise ValueError(
                f"Point-Bench: {path} is not the release the sample ids are pinned to (sha256 {self.data_json_sha256} instead of "
                f"{DATA_JSON_SHA256}). Sample ids are row numbers of data.json, so recorded predictions and pinned id lists would "
                f"name other items. Restore the pinned file; to adopt another release, re-derive the id lists and update "
                f"DATA_JSON_SHA256.")
        rows = json.loads(payload.decode("utf-8"))
        reference = self._reference_map()

        by_file: Dict[Tuple[int, int, int], List[PointBenchSample]] = {}
        for i, r in enumerate(rows):
            category = str(r.get("category", "")).strip().lower()
            if category not in CATEGORIES:
                raise ValueError(f"Point-Bench: row {i} has an unknown category {r.get('category')!r}")
            if "mask_filename" not in r:               # the official loop skips such rows; none exist in the pinned release
                self.skipped_rows.append(i)
                continue
            if not self._wants(category):
                continue
            image = os.path.join(self.data_path, IMAGE_DIR, category, r["image_filename"])
            mask = os.path.join(self.data_path, MASK_DIR, category, r["mask_filename"])
            for p in (image, mask):
                if not os.path.exists(p):
                    raise FileNotFoundError(f"Point-Bench file missing: {p}")
            with Image.open(image) as im:
                width, height = im.size
            with Image.open(mask) as mm:
                mask_size = mm.size
            query = str(r["user_input"])
            counting = category == COUNTING
            n_targets = int(r["count"]) if counting else 1
            if counting and n_targets < 1:
                raise ValueError(f"Point-Bench: counting row {i} has count {r.get('count')!r}")
            ref_orig: List[Point] = []
            ref_shown: List[Point] = []
            in_view: Optional[bool] = None
            in_views: Dict[str, bool] = {}
            question = query
            if category == STEERABLE and r["image_filename"] in reference:       # official get_original_points_info
                ref_orig = [(px * width / 100.0, py * height / 100.0) for px, py in reference[r["image_filename"]]]
                for g in SHOWN_GRIDS:
                    x0, y0, cw, ch, _sw, _sh = shown_frame(width, height, grid=g)
                    shown = [((x - x0) / cw, (y - y0) / ch) for x, y in ref_orig]
                    in_views[g] = all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in shown)
                    if g == self.shown_grid:
                        ref_shown = shown
                in_view = in_views[self.shown_grid]
                question = query + "\n" + reference_sentence(ref_shown)
            sample = PointBenchSample(
                sample_id=f"{category}_{i:04d}", question=question, question_type=category, images=[image], answer="<mask>",
                category=category, row=i, query=query, image_filename=str(r["image_filename"]), mask_path=mask,
                size=(width, height), native_width=width, native_height=height, lowres=min(width, height) < LOWRES_SHORT_EDGE,
                n_targets=n_targets, is_counting=counting, mask_size_mismatch=tuple(mask_size) != (width, height),
                reference_points_original=ref_orig, reference_points_shown=ref_shown, reference_in_view=in_view,
                reference_in_views=in_views,
            )
            sample.image_cluster = sample.sample_id
            by_file.setdefault((os.path.getsize(image), width, height), []).append(sample)
            self.data.append(sample)

        # Items that use the same image: identical files have identical byte size and dimensions, so only such groups are hashed.
        for group in by_file.values():
            if len(group) < 2:
                continue
            first_by_digest: Dict[str, str] = {}
            for s in group:
                with open(s.images[0], "rb") as f:
                    digest = hashlib.sha256(f.read()).hexdigest()
                s.image_cluster = first_by_digest.setdefault(digest, s.sample_id)
        if self.skipped_rows:
            print(f"[PointBench] WARNING: {len(self.skipped_rows)} rows without mask_filename skipped (as the official evaluator does)")
        print(f"[PointBench] Loaded {len(self.data)} items from {path} for the {self.scorer_arm.replace('_', '-')} arm (shown grid: "
              f"{self.shown_grid}, integer convention: {self.coord_format}; {sum(1 for s in self.data if s.lowres)} with a native "
              f"short edge < {LOWRES_SHORT_EDGE} px)")

    # ── masks ────────────────────────────────────────────────────────────

    def mask_info(self, sample: PointBenchSample) -> Dict[str, Any]:
        """Encoded mask and its statistics, cached per sample: ``area_frac`` (mask pixels a point can reach / image pixels) and,
        for each harness grid, the part of the mask inside that arm's centre crop (``visible``: share of the mask; ``chance``:
        share of the shown image it covers)."""
        key = str(sample.sample_id)
        info = self._mask_cache.get(key)
        if info is None:
            binary = load_binary_mask(sample.mask_path)
            width, height = sample.size
            reach = binary[:height, :width]                  # the pixels the official bounds check lets a point reach
            area = int(np.count_nonzero(reach))
            info = encode_mask(binary)
            info["area_px"] = area
            info["area_frac"] = area / float(width * height)
            for g in SHOWN_GRIDS:
                x0, y0, cw, ch, _sw, _sh = shown_frame(width, height, grid=g)
                inside = int(np.count_nonzero(reach[y0:y0 + ch, x0:x0 + cw]))
                info[f"visible_{g}"] = (inside / area) if area else 0.0
                info[f"chance_{g}"] = inside / float(cw * ch)
            self._mask_cache[key] = info
        return info

    # ── scoring ──────────────────────────────────────────────────────────

    def _official(self, sample: PointBenchSample, enc: Dict[str, Any], points: List[Point]) -> Dict[str, Any]:
        """The official decision for parsed points (in the arm's convention): map to the original frame, keep the first point
        (all points for counting), require the count (counting) and every kept point on the mask."""
        if not points:
            return {"correct": False, "reason": "no_points", "n_scored": 0, "hits": 0, "original": [], "kept": []}
        width, height = sample.size
        original = to_original_frame(points, self.coord_format, width, height, self.shown_grid)
        kept = original if sample.is_counting else original[:1]
        kept_read = list(points) if sample.is_counting else list(points[:1])
        hits = sum(1 for x, y in kept if point_hit(enc, x, y, width, height))
        if sample.is_counting and len(kept) != sample.n_targets:
            return {"correct": False, "reason": "count_mismatch", "n_scored": len(kept), "hits": hits, "original": kept, "kept": kept_read}
        ok = hits == len(kept)
        return {"correct": ok, "reason": "ok" if ok else "outside_mask", "n_scored": len(kept), "hits": hits, "original": kept,
                "kept": kept_read}

    def score_item(self, sample: PointBenchSample, prediction: str) -> Dict[str, Any]:
        enc = self.mask_info(sample)
        read = read_answer(prediction or "")
        points, everything = read["points"], read["everything"]
        r = self._official(sample, enc, points)
        full = r if everything == points else self._official(sample, enc, everything)
        # sensitivity: an unbracketed answer text read by its LAST point instead of its first (single-target items)
        last = r
        if read["how"] == "all" and not sample.is_counting and len(points) > 1:
            last = self._official(sample, enc, points[-1:])
        normalized = sum(1 for x, y in r["kept"] if is_normalized(x, y))
        beyond = sum(1 for x, y in r["kept"] if is_normalized(x, y) and not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0))
        convention = "none" if not r["kept"] else "normalized" if normalized == len(r["kept"]) else "integer" if not normalized else "mixed"
        return {
            "score": 1.0 if r["correct"] else 0.0, "correct": bool(r["correct"]), "parsed": bool(points), "parse_rule": read["rule"],
            "reason": r["reason"], "n_points": len(points), "n_points_scored": r["n_scored"], "n_points_in_mask": r["hits"],
            "points_original": [[round(float(x), 2), round(float(y), 2)] if math.isfinite(x) and math.isfinite(y) else None
                                for x, y in r["original"][:100]],
            "point_convention": convention, "n_points_beyond_crop": beyond,
            "n_points_all": len(everything), "score_all_points": 1.0 if full["correct"] else 0.0,
            "score_last_point": 1.0 if last["correct"] else 0.0,
            "n_point_lists": read["n_point_lists"], "several_lists": read["n_point_lists"] > 1,
            "list_preferred": bool(read["list_preferred"]), "range_notes": read["range_notes"],
        }

    def evaluate_single(self, sample: BaseBenchmarkSample, prediction: str) -> Optional[float]:
        return self.score_item(sample, prediction)["score"]

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        """Official success rate over self.data plus category / target-count / mask-area / resolution / view tables."""
        detailed: List[Dict[str, Any]] = []
        missing = 0
        for s in self.data:
            raw = get_prediction(predictions, s.sample_id, default=None)
            if raw is None:
                missing += 1
                raw = ""
            raw = str(raw)
            info = self.mask_info(s)
            r = self.score_item(s, raw)
            single = s.n_targets == 1                       # one point can only pass an item that asks for one
            centre = self._official(s, info, [(0.5, 0.5)])["correct"]
            vis = {g: info[f"visible_{g}"] for g in SHOWN_GRIDS}
            full_both = all(v >= 1.0 for v in vis.values())
            hires = not s.lowres
            detailed.append({
                "sample_id": s.sample_id, "category": s.category, "n_targets": s.n_targets, "n_targets_bin": n_targets_bin(s.n_targets),
                "mask_area_frac": round(info["area_frac"], 6), "area_tercile": area_tercile(info["area_frac"]),
                "native_size": f"{s.native_width}x{s.native_height}", "lowres": bool(s.lowres), "hires": hires,
                "image_cluster": s.image_cluster, "mask_size_mismatch": bool(s.mask_size_mismatch),
                **{f"mask_visible_{g}": round(vis[g], 6) for g in SHOWN_GRIDS},
                "target_view": TARGET_VIEWS[0] if full_both else TARGET_VIEWS[1],
                "reference_in_view": s.reference_in_view,
                **{f"reference_in_view_{g}": s.reference_in_views.get(g) for g in SHOWN_GRIDS},
                # the declared view sensitivity: hires, target fully inside both arms' views, reference point (if any) inside
                # both, mask of the image's size
                "hires_fullview": bool(hires and full_both and all(s.reference_in_views.values()) and not s.mask_size_mismatch),
                "scorer_arm": self.scorer_arm, "shown_grid": self.shown_grid, "coord_format": self.coord_format,
                "chance_p": (info[f"chance_{self.shown_grid}"] if single else 0.0), "centre_hit": bool(centre),
                **r,
                "count_error": (r["n_points"] - s.n_targets) if (s.is_counting and r["parsed"]) else None,
                "prediction": raw,
            })

        def mean(values) -> float:
            values = list(values)
            return float(math.fsum(values) / len(values)) if values else 0.0

        def stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            return {"accuracy": mean(d["score"] for d in rows), "correct": int(sum(d["score"] for d in rows)), "total": len(rows),
                    "chance": mean(d["chance_p"] for d in rows), "centre": mean(1.0 if d["centre_hit"] else 0.0 for d in rows),
                    "unparsed": sum(1 for d in rows if not d["parsed"])}

        def table(key: str, order: Sequence[Any], rows: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
            groups: Dict[Any, List[Dict[str, Any]]] = {}
            for d in (detailed if rows is None else rows):
                groups.setdefault(d[key], []).append(d)
            keys = [k for k in order if k in groups] + sorted((k for k in groups if k not in order), key=str)
            return {str(k): stats(groups[k]) for k in keys}

        def cohort(rows: List[Dict[str, Any]], rule: str) -> Dict[str, Any]:
            per_cat = table("category", CATEGORIES, rows)
            return {"rule": rule, **stats(rows), "category_mean_accuracy": mean(st["accuracy"] for st in per_cat.values()),
                    "n_clusters": len({d["image_cluster"] for d in rows}), "per_category": per_cat}

        total = len(detailed)
        correct = int(sum(d["score"] for d in detailed))
        per_category = table("category", CATEGORIES)
        for c, st in per_category.items():
            st["name"] = CATEGORY_NAMES.get(c, c)
        counting = [d for d in detailed if d["category"] == COUNTING]
        counted = [d for d in counting if d["parsed"]]
        single = [d for d in detailed if d["category"] != COUNTING]
        valid = [d for d in detailed if not d["mask_size_mismatch"]]
        rules: Dict[str, int] = {}
        for d in detailed:
            rules[d["parse_rule"]] = rules.get(d["parse_rule"], 0) + 1
        clusters: Dict[str, int] = {}
        for d in detailed:
            clusters[d["image_cluster"]] = clusters.get(d["image_cluster"], 0) + 1
        cluster_hist: Dict[str, int] = {}
        for n in clusters.values():
            cluster_hist[str(n)] = cluster_hist.get(str(n), 0) + 1
        conventions: Dict[str, int] = {}
        for d in detailed:
            conventions[d["point_convention"]] = conventions.get(d["point_convention"], 0) + 1
        results: Dict[str, Any] = {
            "benchmark": "Point-Bench",
            "scorer_arm": self.scorer_arm,
            "coord_format": self.coord_format,
            "shown_grid": self.shown_grid,
            "data_json_sha256": self.data_json_sha256,
            "total_samples": total,
            "correct_samples": correct,
            "overall_accuracy": correct / max(total, 1),
            "category_mean_accuracy": mean(st["accuracy"] for st in per_category.values()),
            "overall_aggregation": "overall_accuracy = successes / items (the official evaluator's success rate, micro); "
                                   "category_mean_accuracy = mean of the category accuracies (macro, the paper table's form)",
            "n_items": total,
            "missing_predictions": missing,                                   # ids absent from the prediction dict (scored 0, also unparsed)
            "unparsed_predictions": sum(1 for d in detailed if not d["parsed"]),   # no point could be read (incl. empty / missing)
            "degenerate_predictions": rules.get(DEGENERATE_RULE, 0),          # unparsed because beyond a reading bound
            "parse_rule_counts": {k: rules[k] for k in sorted(rules)},
            "point_convention_counts": {k: conventions[k] for k in sorted(conventions)},   # of the scored points of each row
            "beyond_crop_predictions": sum(1 for d in detailed if d["n_points_beyond_crop"]),   # normalized pairs outside [0, 1]
            "reading_bounds": {"max_box_depth": MAX_BOX_DEPTH, "max_answer_chars": MAX_ANSWER_CHARS, "max_tex_depth": MAX_TEX_DEPTH,
                               "max_digit_run": MAX_DIGIT_RUN, "max_box_tokens": MAX_BOX_TOKENS, "max_json_openers": MAX_JSON_OPENERS,
                               "normalized_reach": NORMALIZED_REACH},
            "chance_accuracy": mean(d["chance_p"] for d in detailed),         # one uniformly random point of the shown image
            "centre_point_accuracy": mean(1.0 if d["centre_hit"] else 0.0 for d in detailed),   # the point (0.5, 0.5)
            "mean_mask_area_fraction": mean(d["mask_area_frac"] for d in detailed),
            "per_category": per_category,
            "per_category_n": {c: st["total"] for c, st in per_category.items()},
            "per_category_chance": {c: st["chance"] for c, st in per_category.items()},
            "per_n_targets": table("n_targets_bin", N_TARGET_BINS),
            "per_area_tercile": table("area_tercile", AREA_TERCILES),
            "per_lowres": table("lowres", [False, True]),
            "per_target_view": table("target_view", TARGET_VIEWS),
            "per_mask_size_mismatch": table("mask_size_mismatch", [False, True]),
            "cohorts": {
                "hires": cohort([d for d in detailed if d["hires"]], f"native short edge >= {LOWRES_SHORT_EDGE} px"),
                "lowres": cohort([d for d in detailed if d["lowres"]], f"native short edge < {LOWRES_SHORT_EDGE} px"),
                "hires_fullview": cohort([d for d in detailed if d["hires_fullview"]],
                                         "hires, target fully inside both arms' views, reference point (if any) inside both, mask of the image's size"),
                "hires_valid_mask": cohort([d for d in detailed if d["hires"] and not d["mask_size_mismatch"]], "hires, mask of the image's size"),
            },
            "lowres_items": sum(1 for d in detailed if d["lowres"]),
            "mask_size_mismatch_items": total - len(valid),
            "targets_outside_this_arm_view": sum(1 for d in detailed if d[f"mask_visible_{self.shown_grid}"] <= 0.0),
            "reference_points_outside_this_arm_view": sum(1 for d in detailed if d["reference_in_view"] is False),
            "counting": {
                "n": len(counting),
                "count_match": sum(1 for d in counted if d["count_error"] == 0),              # right number of points
                "count_mismatch": sum(1 for d in counted if d["count_error"] != 0),
                "count_match_all_in_mask": sum(1 for d in counting if d["correct"]),
                "count_match_some_outside": sum(1 for d in counted if d["count_error"] == 0 and not d["correct"]),
                "mean_abs_count_error": mean(abs(d["count_error"]) for d in counted),
                "over_count": sum(1 for d in counted if d["count_error"] > 0),
                "under_count": sum(1 for d in counted if d["count_error"] < 0),
                "several_lists": sum(1 for d in counting if d["several_lists"]),             # answers split over lists: last list read
            },
            "multi_point_single_target_predictions": sum(1 for d in single if d["n_points"] > 1),   # only the first point is scored
            "unbracketed_multi_point_single_target_predictions": sum(                       # rows to read by hand: first tuple of prose
                1 for d in single if d["n_points"] > 1 and ":all:" in d["parse_rule"]),
            "several_lists_predictions": sum(1 for d in detailed if d["several_lists"]),
            "list_preferred_predictions": sum(1 for d in detailed if d["list_preferred"]),
            "range_note_predictions": sum(1 for d in detailed if d["range_notes"]),
            "sensitivity": {
                "all_points_accuracy": mean(d["score_all_points"] for d in detailed),  # every point of the answer text (no list choice)
                "all_points_rows_differing": sum(1 for d in detailed if d["score_all_points"] != d["score"]),
                "last_point_accuracy": mean(d["score_last_point"] for d in detailed),  # unbracketed answers read by their last point
                "last_point_rows_differing": sum(1 for d in detailed if d["score_last_point"] != d["score"]),
                "valid_mask_accuracy": mean(d["score"] for d in valid),               # without the mask_size_mismatch items
                "valid_mask_n": len(valid),
            },
            "cluster_key": "image_cluster",
            "n_clusters": len(clusters),
            "cluster_size_histogram": {k: cluster_hist[k] for k in sorted(cluster_hist, key=int)},
            "detailed_results": detailed,
        }
        if output_dir:
            write_results_summary(output_dir, results)
            write_json(os.path.join(output_dir, "results_details.json"), detailed)
        self.pretty_print_results(results)
        return results

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        print(f"\n{'=' * 86}")
        print(f"Point-Bench Results  ({str(results.get('scorer_arm', '?')).replace('_', '-')} arm: shown grid {results['shown_grid']}, "
              f"integer convention {results['coord_format']})")
        print(f"{'=' * 86}")
        print(f"Items: {results['total_samples']}  Correct: {results['correct_samples']}  "
              f"Success rate: {results['overall_accuracy'] * 100:.2f}%  (mean of categories {results['category_mean_accuracy'] * 100:.2f}%; "
              f"random point {results['chance_accuracy'] * 100:.1f}%, centre point {results['centre_point_accuracy'] * 100:.1f}%; "
              f"unparsed {results['unparsed_predictions']}, missing {results['missing_predictions']})")
        for name, co in results.get("cohorts", {}).items():
            if co["total"]:
                print(f"  {name:<17s} {co['accuracy'] * 100:>6.2f}%  {co['correct']:>4d} / {co['total']:<4d} (random point {co['chance'] * 100:.1f}%, "
                      f"centre {co['centre'] * 100:.1f}%, unparsed {co['unparsed']})")
        c = results["counting"]
        if c["n"]:
            print(f"Counting: {c['count_match']} of {c['n']} with the right number of points ({c['count_match_all_in_mask']} of them all "
                  f"on the mask); over {c['over_count']}, under {c['under_count']}, mean |error| {c['mean_abs_count_error']:.2f}")
        for title, key in (("Category", "per_category"), ("Targets", "per_n_targets"), ("Mask area", "per_area_tercile"),
                           ("Low resolution", "per_lowres"), ("Target view", "per_target_view")):
            tab = results.get(key, {})
            if not tab:
                continue
            print(f"\n{title:<16s} {'Acc':>8s} {'Random':>7s} {'Centre':>7s} {'Correct':>8s} {'Total':>6s} {'Unparsed':>9s}")
            print(f"{'-' * 16} {'-' * 8} {'-' * 7} {'-' * 7} {'-' * 8} {'-' * 6} {'-' * 9}")
            for name, st in tab.items():
                label = st.get("name", name)
                print(f"{label:<16s} {st['accuracy'] * 100:>7.2f}% {st['chance'] * 100:>6.1f}% {st['centre'] * 100:>6.1f}% "
                      f"{st['correct']:>8d} {st['total']:>6d} {st['unparsed']:>9d}")
        s = results["sensitivity"]
        print(f"\nSensitivities: every point of the answer text {s['all_points_accuracy'] * 100:.2f}% ({s['all_points_rows_differing']} rows differ); "
              f"last point of unbracketed answers {s['last_point_accuracy'] * 100:.2f}% ({s['last_point_rows_differing']} rows differ); "
              f"without {results['mask_size_mismatch_items']} mis-sized masks {s['valid_mask_accuracy'] * 100:.2f}% (n {s['valid_mask_n']})")
        print(f"Reading: {results.get('degenerate_predictions', 0)} beyond a bound, {results.get('several_lists_predictions', 0)} with several "
              f"point lists, {results.get('beyond_crop_predictions', 0)} with a normalized point beyond the crop; scored points by convention "
              f"{results.get('point_convention_counts', {})}")
        print(f"{'=' * 86}\n")
