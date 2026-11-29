"""BEAR (a benchmark of atomic embodied capabilities of multimodal language models) -- data loader, 32-frame policy and scorer.

BEAR asks 4,468 questions in six categories. Three answer types occur: an option letter (2,562 questions), one point (960) and
one bounding box (946).

    category            skill (annotation file)     n     media                   answer   official grading
    pointing            general_object              340   1 image                 point    point inside the target mask
                        semantic_part               314   1 image                 point
                        spatial_relationship        306   1 image                 point
    bbox                general_object              340   1 image                 box      IoU of the box with the target mask
                        semantic_part               300   1 image                 box
                        spatial_relationship        306   1 image                 box
    trajectory          gripper                     312   1 image (arrows drawn)  letter   option letter (language-model judge)
                        human_hand                  297   1 image (arrows drawn)  letter
                        object                      300   1 image (arrows drawn)  letter
    spatial_reasoning   object_localization         307   1 video                 letter
                        path_planning               207   1 video + 1 image       letter   (89 questions have three options)
                        relative_direction          300   1 video + 1 image       letter
    task_planning       next_action_prediction      300   1 video                 letter
                        task_progress_reasoning     300   1 video (59 files)      letter
    long_horizon        35 episodes, 239 questions        video and / or image    letter   + episode-strict accuracy
                        (skills from the row's ``subcategory``: next_action_prediction 66, path_planning 42, pointing 40,
                        relative_direction 39, trajectory 29, object_localization 22, unspecified 1; 191 questions carry a
                        video and an image, 45 a video only, 3 an image only)

Data layout (``data/BEAR/``, the Hugging Face dataset repository as released, MIT licence):
    <category>/<skill>_official.json        one JSON list per skill; rows {idx, question, image, video, mask, options, gt,
                                            category, bbox} (``options`` a letter -> text mapping or "", ``gt`` a letter or "")
    long_horizon/vqa_all_episodes.json      239 rows with ``subcategory`` and ``episode_id`` in addition
    <category>/<folder>/...                 the media, named in the rows relative to the category folder: JPEG / PNG images,
                                            JPEG target masks (pointing, bbox), MP4 clips (H.264 or MPEG-4 part 2, no audio)
    eval.py, run_*.py, util/                the official runner and scorer (read for this port; never imported or executed)
The 15 annotation files are pinned by sha256 (``PINNED_ANNOTATION_SHA256``); the loader RAISES on any other file, because the
sample ids are the files' ``idx`` values and every stratum, gold and cluster below is a statement about these files.
Release facts handled by rule, never per item: three ``gt`` values carry blanks (" B ") and are stripped; 59 rows carry an
unused ``answer`` field; ``bbox`` (a pixel box on 75 rows of the spatial-relationship files; it is the tight box of the mask
region > 127) is not used by the official scorer and not used here; one long-horizon row has an empty ``subcategory`` (skill
"unspecified"); the long-horizon ``idx`` values skip 183.
Stored sizes. Images: 112x73 .. 2592x1944 px (pointing / bbox), 474x438 .. 1810x1320 (trajectory), 640x480 .. 1382x1036
(observation images of spatial_reasoning), 602x445 .. 1364x1020 (long_horizon). Clips: 640x480 (1,149 of 1,279), 1920x1080
(55 task_progress_reasoning clips), 480x640 (44) and 1296x968 (31); 20-90 frames per second, 0.5-434 s. The 300
next_action_prediction clips store 640x480 pixels with a 4:3 pixel aspect (a 16:9 picture); frames are extracted as stored,
as the official runner reads them. 398 questions have media with a short edge below 480 px (``lowres``): pointing 199,
bbox 184 (373 of these in the semantic_part skill, where they are the majority), trajectory 11, long_horizon 4.

Shared media. Many questions share their media: the pointing and bbox files of a skill use the same images, several folders
hold byte-identical copies of one file under different names (492 of the 1,279 clips, one clip 101 times; 2,556 of the 3,493
images), a task_progress_reasoning clip carries 3-6 questions and a long-horizon episode 2-16. ``cluster`` (the key for
clustered statistics) is the connected component of questions that share any media content (images by sha256; clips by a
fingerprint of their size and their first and last 64 KiB) or a long-horizon episode; its value is the smallest sample id of
the component. ``cluster_recording`` is a second, coarser key: those clusters joined further over clips whose first extracted
frame is byte-identical (one recording stored under several names and cut to different lengths). It is read from the frame
caches on disk for the clips of the questions the loader scores (the active config's ``sample_ids``, else every loaded
question); a clip without a cache joins nothing (``recording_clips_without_cache`` counts them), and the key is brought up to
date whenever ``evaluate`` runs. It is a lower bound of the recording-level grouping (same start only).

Sample. sample_id = "<category>_<skill>_<idx>" for the 15 skill files ("pointing_general_object_0007",
"spatial_reasoning_path_planning_0123") and "long_horizon_<idx>" for the episode file, ``idx`` being the row's own index, four
digits: unique, stable for the pinned files and filesystem-safe. question = [media note + newline] + the row's question
(outer whitespace stripped) + newline + the answer-format sentence of its answer type (below); ``data_specific_prompt`` is
empty, so nothing else is added. ``choices`` = the option texts in letter order for letter questions (both entrypoints append
them as "A. .." lines), empty otherwise. answer = the gold letter, or "<mask>". question_type = category. Further fields:
skill, answer_type (letter | point | box), media_type (image | video | video+image), official_category (the row's
``category``), episode_id, idx, n_options, answer_index, gold_text, image_file / video_file / mask_file (relative paths),
image_size / video_size ("WxH" as stored), short_edge (the smallest short edge of the item's media), lowres (short_edge
< 480 px), clip_frames / clip_duration_s / clip_fps (MP4 header), cluster, cluster_recording.

Prompt. Official text kept: the question. Official text not sent: the runner's wrappers ("The question is: ", the "Options:"
header with "A: text" lines, a filler line "D: N/A" on three-option questions) and its output-format instructions ("Please
directly provide the correct option." / "Please reason step by step ..."). One answer-format sentence per answer type:
    letter  ``LETTER_PROMPT``  "Answer with the option's letter from the given choices directly."
    point   ``POINT_PROMPT``   the official format text: "(x, y)", x left to right, y top to bottom, normalized to [0, 1]
    box     ``BOX_PROMPT``     the official format text: "(x1, y1, x2, y2)", top-left and bottom-right corner, normalized
The official runner sends text between the media of a video + image question ("This is the history video ..." / "This is the
current observation ..."); the entrypoints here send all images first, so such a question starts with ``MEDIA_NOTE`` ("All
images except the last one are frames of the video, in temporal order. The last image is a separate still image, not a
frame of the video; it shows the current observation."): the wording of the official single-image variant of the same
prompt, plus the statement that the last image is no frame of the video (an entrypoint that lists the images with frame
indices lists it like one). Both arms receive the same sentence. Video-only and image-only questions carry no note.
Long-horizon questions that name a video and an image are given both, like the spatial-reasoning questions of the same
shape; the official runner routes them by their ``category`` value to its video-only path and drops the image, although 66
of them ask about dots or arrows that exist only in that image (declared deviation).

Frames. Images are passed at their stored size (the entrypoints resize later). A clip goes through the shared ffmpeg
extraction at ``video_max_fps`` = 4 (``DECLARED_VIDEO_MAX_FPS``; the dataset configs set it, any other value raises when
frames are requested) into ``.frame_cache/<clip>.fps4/`` next to the clip: the cache name carries the cap, the extraction
is written into a private directory and published with one rename (two workers that meet on an uncached clip cannot
corrupt it), and a cache whose frame count does not fit the clip's duration raises. ``_extract_frames`` then returns the
inclusive-uniform min(k, n) of the n cached frames, positions round(i * (n - 1) / (k - 1)): k = 32 for a video question,
31 for a video + image question, whose image follows as the last entry (32 entries at most). Both entrypoints keep every
entry of a list of 32 or fewer, so the two arms see the same files. ``frame_indices`` are the helper's nominal source
indices (round(i x source fps / cap); the frame the extraction emits lies a few source frames after its nominal index). The
image of a video + image question is not a frame of the clip: its index is the clip's frame count from the MP4 header, one
past the clip's last frame, and ``total_video_frames`` / ``duration_sec`` are the header's frame count and duration (the
shared probe derives its count from a rounded duration and can be one frame short, which would hand the image the index of
the clip's real last frame). The first and last entries are the first and last CACHED frame, not the clip's: the extraction
starts about a tenth of a second into the clip and ends up to a quarter of a second before its end, the same for both arms.
The official runner samples 16 frames per clip (first and last included) and no observation image for long-horizon
questions.

Scoring (``score_item``), official rule per answer type (eval.py):
  letter  official: a language model (gpt-4o-mini) reads the reply and the options and names the chosen letter, which is
          compared with ``gt``. The judge only extracts; it is replaced by deterministic reading (declared deviation): the
          shared letter-extraction section of the letter evaluators (embspatial.py's ``_LETTERS`` .. ``resolve_choice`` with
          its one patched statement, described where the block starts), applied
          to the reply's last answer text. An undecided answer ("A or B") is unparsed; the exact text of one option is credited;
          a letter beyond the question's options ("D" on a three-option question) is wrong (``out_of_range``). The section
          recognises an undecided answer only in the shapes "X or Y" / "X, Y" / "X / Y"; an answer text that names several
          letters in another shape ("A, B, C", "A (or B)", "C is correct because option A is too far.") is read by the same
          rules and credited to one of them. Such a row is flagged, never re-read: ``letters_named`` is the number of
          distinct option letters of the question that the scored answer text names: a capital that stands alone, or a
          lower-case letter in a position where the section reads one (in round brackets, before one of ") . : - , ; }",
          or as the last token of the text), so "(a) or (b)", "a, b" and "A (c)" count 2 like "A, B". A leading
          "X. <text of option X>" counts as X alone.
  point   official: the first "(x, y)" of the reply, as fractions of the image; hit iff pixel (int(x * W), int(y * H)) lies
          inside the image and the mask value there is > 0. Here: every point of the answer (``read_points``: pointbench's
          reading of the answer text) must hit; a reply that lists a hit and a miss is undecided and scores 0.
          ``score_first_point`` / ``score_last_point`` keep the first-match reading and its mirror per row.
  box     official: the first "(x1, y1, x2, y2)" of the reply, as fractions; corners int(x * W) .. clamped to the image, a
          box with x2 <= x1 or y2 <= y1 scores 0, else IoU between the filled box (both corner pixels included) and the
          mask (> 0) -- an IoU with the target REGION, so no box reaches 1. Reference values, not ceilings, measured on
          the 188 box questions of the dataset config bear_c1000.json: the
          tight box of the > 0 region scores its fill ratio (0.62 on average), the tight box of the > 127 region -- the
          object without the compression halo -- scores more against the same mask (0.65).
          Here: the same IoU for every box of the answer, the smallest one counts (``iou_first`` / ``iou_last`` per row).
          The category metric is the mean IoU; ``score`` of a box row is its IoU.
  bare    numbers: an answer text that consists of exactly two numbers (point question) or four numbers (box question) and
          separators (commas, semicolons, whitespace) -- "0.43, 0.52", the content of "\\boxed{0.1, 0.2, 0.5, 0.6}" -- is
          read as that point / box, and a decimal written with a leading dot (".43") is read as "0.43"; both on either
          path. Not read (declared limits): percent values ("43%, 52%"), named values ("x=0.43, y=0.52"), corners given
          in words ("Top-left: (a, b), Bottom-right: (c, d)", "(a, b) to (c, d)"), a box given as (x, y, width, height)
          (read as corners, as the official scorer does), a four-corner polygon (read as two boxes).
  masks   are JPEG files; the official test "> 0" also counts their compression halo (the > 0 region is 4-8 % larger than
          the > 127 region at the median). The official test is the score; ``score_gt127`` is the same rule with "> 127".
Frame of an answer. Each arm sees an image after its own centre crop and resize, so points and boxes are read in the frame
of the image the arm was shown and mapped back to the stored image before the official rule is applied -- the mechanism of
pointbench.py / pointing_common.py: a pair or quadruple with all values in [0, 1] is normalized to the shown image (the
official convention), one written with a fractional value and all |values| <= 3 is normalized beyond the crop, any other
is read by the arm's integer convention. The convention is declared, not detected: an integer answer written on the other
arm's scale is scored on the wrong one. Two diagnostics per point and box row make that visible: ``score_other_integer``
(the same answer with its integer pairs read on the other declared convention; equal to ``score`` when the answer holds no
integer pair) and ``integer_exceeds_shown`` (an integer value above the width or height of the image the arm was shown, which
cannot be a pixel of that image). A loader that holds point or box questions therefore belongs to ONE arm:
``BEARBench.__init__`` RAISES unless ``SPATIAL_AGENT_SHOWN_GRID`` and ``SPATIAL_AGENT_POINT_COORD_FORMAT`` are both set and
form a declared pair (pi3 + relative_1000 for the no-tool arm, da3 + absolute_shown for the agent arm; ``pointbench.ARM_FRAMES``).
The pair is captured at construction and written into the summary and into every point and box row. Letter questions do not
depend on it; a loader whose questions are all letter questions (``question_type`` filter, or the active config's
``sample_ids``) starts without the pair, and scoring a point or box question with such a loader raises.
Reading an answer (the same on the agent's raw final answer and on ``cot_baseline._extract_boxed(reply)``): the answer texts
of a reply are found by pointbench's box reading (``peel_wrappers`` / ``answer_boxes`` / ``unboxed_text``: outer wrappers
taken off, boxes brace-balanced, the remnant the baseline's greedy strip leaves of a multi-box reply, empty boxes ignored).
A letter is read from the LAST answer text only; a point or box from the last answer text that holds one. Replies beyond
pointbench's reading bounds are unparsed (``unparsed:degenerate``).
Limits of the two-path agreement. The box reading is pointbench's, and so are the two declared classes of replies whose
raw and stripped forms can be read differently (pointbench's docstring, "Limits of the two-path agreement"); they hold for
letters, points and boxes alike. (1) The remnant class (``pointbench.in_remnant_class``): a raw reply that holds a "}"
which closes nothing and that the baseline's strip changes is read as what the strip leaves of a multi-box reply, while
the baseline path strips it once more. (2) The box-depth class: the first ``\\boxed{`` of the reply is never closed and
the strip changes the reply. The open box counts as a nesting level on the raw path only (the strip removes it), so the
bound of 32 nested boxes (``pointbench.MAX_BOX_DEPTH``) bites one level earlier there: 33 openers, the answer and 32 "}"
are ``unparsed:degenerate`` (score 0) as a raw reply and are read once stripped; 32 openers with 31 "}" are read on both
paths, 34 with 33 on neither. A difference inside this class always has that origin -- the raw reply is beyond the box
depth, its stripped form is not -- and needs at least 33 ``\\boxed{`` openers in one reply. The stripped form is then
read, plainly unparsed, or beyond another reading bound; in the last case both paths give ``unparsed:degenerate`` and only
``n_answer_texts`` differs (0 for the raw reply). Outside the two classes both paths give the same reading and the same
flags. When two arms are compared, the replies of either class should be counted per arm first (the first class with
``pointbench.in_remnant_class``, the second by its 33 openers).
Per row: ``n_answer_texts`` (blank ones not counted), ``answers_disagree`` (the reply's answer texts name different letters,
or hold different points / boxes -- a revision or a hedge across boxes; the last one is scored) and
``disagreeing_answers`` (``answers_disagree``, or a letter row with ``letters_named`` > 1): the flag of the "without
disagreeing answers" sensitivity, which drops a question when either arm's row carries it.
Further declared limits of the reading: a reply cut inside a box whose content ends with a brace of its own
("\\boxed{\\textbf{D}") is unparsed or read from the fragment; a later box written with a space ("\\boxed {C}") is not an
answer box of its own; "The answer is {C}" is unparsed; free-text letter answers a judge would credit ("B, since A and C
diverge.", "The gripper will follow the green arrow.") are unparsed; a final answer that restates the image extent as a
quadruple is scored with the smaller IoU. All of them are the same on both paths.
Declared deviations from the official protocol: deterministic letter reading instead of the judge; answers read from the
final answer / the box instead of the first match in the whole reply; all-points / smallest-IoU instead of first match;
per-arm frame and integer conventions (the official scorer multiplies every number by the image size); negative numbers
and square brackets accepted; harness prompt layout; 32 frames at 4 fps instead of 16; the long-horizon image kept.

Metrics (``evaluate``): ``overall_accuracy`` = mean item score (accuracy on letter and point questions, IoU on box
questions), ``category_mean_score`` = unweighted mean of the six category scores, per_category / per_category_skill /
per_answer_type / per_media_type / per_lowres tables (score, n, unparsed, chance), ``bbox_mean_iou``,
``long_horizon_episode_strict`` (official: an episode counts when all of its loaded questions are right), missing /
unparsed / out-of-range counts, the counts of flagged rows (``answers_disagree_predictions``, ``multi_letter_predictions``,
``disagreeing_answers_predictions``, ``multi_point_predictions``, ``multi_box_predictions``, ``integer_predictions``,
``integer_exceeds_shown_predictions``), ``sensitivity`` (first / last point and box, mask threshold 127, integers on the
other convention, the arm's scores without its flagged rows), chance and prior fields (1 / options, majority letter,
majority gold text, longest and shortest option, centre point, one random point, full-image box, centre box), the
cluster-size histograms of both cluster keys and ``detailed_results``: one row per item with sample_id, score, parse_rule,
unparsed, category, skill, answer_type, media_type, lowres, cluster, cluster_recording, episode_id, n_answer_texts,
answers_disagree, disagreeing_answers and, on point and box rows, scorer_arm / shown_grid / coord_format,
score_other_integer and integer_exceeds_shown.

Reference: Hugging Face dataset repository ``yqi19/BEAR-benchmark`` (README.md, eval.py, run_api_model.py, util/prompt_generation.py).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import unicodedata
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from spatial_agent.evals.base import BaseBenchmark, BaseBenchmarkSample, default_video_frame_cache_dir, extract_video_frames
from spatial_agent.evals.crosspointbench import COORD_FORMAT_ENV, SHOWN_GRID_ENV, SHOWN_GRIDS, shown_frame, to_original
from spatial_agent.evals.pointbench import (ARM_FRAMES, DEGENERATE_RULE, DegenerateReply, NORMALIZED_REACH, answer_boxes,
                                            is_normalized, normalise_answer, peel_wrappers, read_answer, unboxed_text)
from spatial_agent.evals.scoring import get_prediction, write_json, write_results_summary


# ── clip facts from the container header (ISO base media file format: MP4 / MOV) ──────────────────────────────────────

_MOOV_MAX_BYTES = 64 << 20           # a movie header larger than this is not read


def _iter_boxes(buf: bytes, start: int, end: int) -> Iterator[Tuple[bytes, int, int]]:
    """(type, payload start, box end) of every box in ``buf[start:end]``; stops at a size that does not fit."""
    pos = start
    while pos + 8 <= end:
        size, typ = struct.unpack_from(">I4s", buf, pos)
        head = 8
        if size == 1:                                    # 64-bit size follows the type
            if pos + 16 > end:
                return
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            head = 16
        elif size == 0:                                  # the box runs to the end of its container
            size = end - pos
        if size < head or pos + size > end:
            return
        yield typ, pos + head, pos + size
        pos += size


def _find_box(buf: bytes, span: Optional[Tuple[int, int]], name: bytes) -> Optional[Tuple[int, int]]:
    """(payload start, box end) of the first ``name`` box directly inside ``span``, or None."""
    if span is None:
        return None
    for typ, a, b in _iter_boxes(buf, span[0], span[1]):
        if typ == name:
            return a, b
    return None


def read_mp4_video_info(path: str) -> Dict[str, Any]:
    """Facts about the first video track of an MP4 / MOV file, read from the movie header (``moov`` box) without decoding:
    width, height (of the sample entry; swapped when the track matrix is a quarter turn, which ffmpeg applies on extraction),
    frames (sum of the sample counts of ``stts``), duration_s (sum of the sample durations / media timescale; the ``mdhd``
    duration when ``stts`` gives none), fps (frames / duration_s), timescale (media ticks per second), frame_ticks (the
    duration of every frame in ticks when the track has a constant frame rate, i.e. a single ``stts`` entry; else None), codec
    (sample-entry fourcc, "avc1" = H.264), major_brand (``ftyp``) and the numbers of video and audio tracks. Raises ValueError
    when the file has no movie header or no video track. The extracted JPEG frames have this width x height (no resize in the
    dataset configs)."""
    size = os.path.getsize(path)
    moov: Optional[bytes] = None
    brand = ""
    with open(path, "rb") as f:
        pos = 0
        while pos + 8 <= size:                           # walk the top-level boxes; only ftyp and moov are read
            f.seek(pos)
            head = f.read(16)
            if len(head) < 8:
                break
            n, typ = struct.unpack_from(">I4s", head, 0)
            hdr = 8
            if n == 1:
                if len(head) < 16:
                    break
                n = struct.unpack_from(">Q", head, 8)[0]
                hdr = 16
            elif n == 0:
                n = size - pos
            if n < hdr or pos + n > size:
                break
            if typ == b"ftyp" and n >= hdr + 4:
                f.seek(pos + hdr)
                brand = f.read(4).decode("latin-1").strip()
            elif typ == b"moov":
                if n > _MOOV_MAX_BYTES:
                    raise ValueError(f"{path}: movie header of {n} bytes exceeds the {_MOOV_MAX_BYTES}-byte limit")
                f.seek(pos + hdr)
                moov = f.read(n - hdr)
                break
            pos += n
    if moov is None:
        raise ValueError(f"{path}: no movie header (moov box) -- not an MP4 / MOV file, or truncated")

    video: Optional[Dict[str, Any]] = None
    n_video = n_audio = 0
    for typ, a, b in _iter_boxes(moov, 0, len(moov)):
        if typ != b"trak":
            continue
        mdia = _find_box(moov, (a, b), b"mdia")
        hdlr = _find_box(moov, mdia, b"hdlr")
        handler = moov[hdlr[0] + 8:hdlr[0] + 12] if hdlr and hdlr[1] - hdlr[0] >= 12 else b""
        if handler == b"soun":
            n_audio += 1
        if handler != b"vide":
            continue
        n_video += 1
        if video is not None:
            continue                                     # facts come from the first video track
        mdhd = _find_box(moov, mdia, b"mdhd")
        stbl = _find_box(moov, _find_box(moov, mdia, b"minf"), b"stbl")
        stsd = _find_box(moov, stbl, b"stsd")
        stts = _find_box(moov, stbl, b"stts")
        if not (mdhd and stsd and stts) or stsd[1] - stsd[0] < 8 + 36 or stts[1] - stts[0] < 8:
            raise ValueError(f"{path}: the video track lacks mdhd / stsd / stts")
        if moov[mdhd[0]] == 1:                           # version 1: 64-bit times
            timescale, media_duration = struct.unpack_from(">IQ", moov, mdhd[0] + 20)
        else:
            timescale, media_duration = struct.unpack_from(">II", moov, mdhd[0] + 12)
        entry = stsd[0] + 8                              # first sample entry: size, fourcc, 6 + 2 + 16 bytes, width, height
        codec = moov[entry + 4:entry + 8].decode("latin-1").strip()
        width, height = struct.unpack_from(">HH", moov, entry + 32)
        n_entries = struct.unpack_from(">I", moov, stts[0] + 4)[0]
        if stts[0] + 8 + 8 * n_entries > stts[1]:
            raise ValueError(f"{path}: truncated stts box")
        frames = ticks = 0
        frame_ticks: Optional[int] = None
        for i in range(n_entries):
            count, delta = struct.unpack_from(">II", moov, stts[0] + 8 + 8 * i)
            frames += count
            ticks += count * delta
            frame_ticks = int(delta) if n_entries == 1 else None
        tkhd = _find_box(moov, (a, b), b"tkhd")
        rotated = False
        if tkhd:
            off = tkhd[0] + (52 if moov[tkhd[0]] == 1 else 40)       # the 3 x 3 display matrix {a, b, u, c, d, v, x, y, w}
            if off + 20 <= tkhd[1]:
                m_a, m_b = struct.unpack_from(">ii", moov, off)
                m_c, m_d = struct.unpack_from(">ii", moov, off + 12)
                rotated = m_a == 0 and m_d == 0 and m_b != 0 and m_c != 0
        if rotated:
            width, height = height, width
        if not (timescale and frames and width and height):
            raise ValueError(f"{path}: degenerate video track (timescale {timescale}, frames {frames}, size {width}x{height})")
        duration = (ticks or media_duration) / timescale
        video = {"width": int(width), "height": int(height), "frames": int(frames), "duration_s": float(duration),
                 "fps": float(frames / duration) if duration else 0.0, "timescale": int(timescale), "frame_ticks": frame_ticks,
                 "codec": codec, "rotated": rotated}
    if video is None:
        raise ValueError(f"{path}: no video track in the movie header")
    video.update({"major_brand": brand, "video_tracks": n_video, "audio_tracks": n_audio})
    return video


Point = Tuple[float, float]
Quad = Tuple[float, float, float, float]

# (sample-id prefix, annotation file, category, skill, answer type, the rows' own ``category`` value). The long-horizon
# file takes its skill from each row's ``subcategory`` and holds three ``category`` values.
ANNOTATIONS: Tuple[Tuple[str, str, str, Optional[str], str, Optional[str]], ...] = (
    ("pointing_general_object", "pointing/general_object_pointing_official.json", "pointing", "general_object", "point", "pointing"),
    ("pointing_semantic_part", "pointing/semantic_part_pointing_official.json", "pointing", "semantic_part", "point", "pointing"),
    ("pointing_spatial_relationship", "pointing/spatial_relationship_pointing_official.json", "pointing", "spatial_relationship", "point", "pointing"),
    ("bbox_general_object", "bbox/general_object_bbox_official.json", "bbox", "general_object", "box", "bbox"),
    ("bbox_semantic_part", "bbox/semantic_part_bbox_official.json", "bbox", "semantic_part", "box", "bbox"),
    ("bbox_spatial_relationship", "bbox/spatial_relationship_bbox_official.json", "bbox", "spatial_relationship", "box", "bbox"),
    ("trajectory_gripper", "trajectory/gripper_trajectory_official.json", "trajectory", "gripper", "letter", "trajectory"),
    ("trajectory_human_hand", "trajectory/human_hand_trajectory_official.json", "trajectory", "human_hand", "letter", "trajectory"),
    ("trajectory_object", "trajectory/object_trajectory_official.json", "trajectory", "object", "letter", "trajectory"),
    ("spatial_reasoning_object_localization", "spatial_reasoning/object_localization_official.json", "spatial_reasoning", "object_localization", "letter", "object localization"),
    ("spatial_reasoning_path_planning", "spatial_reasoning/path_planning_official.json", "spatial_reasoning", "path_planning", "letter", "path planning"),
    ("spatial_reasoning_relative_direction", "spatial_reasoning/relative_direction_official.json", "spatial_reasoning", "relative_direction", "letter", "relative direction"),
    ("task_planning_next_action_prediction", "task_planning/next_action_prediction_official.json", "task_planning", "next_action_prediction", "letter", "next action prediction"),
    ("task_planning_task_progress_reasoning", "task_planning/task_progress_reasoning_official.json", "task_planning", "task_progress_reasoning", "letter", "task progress reasoning"),
    ("long_horizon", "long_horizon/vqa_all_episodes.json", "long_horizon", None, "letter", None),
)
# sha256 of each annotation file; sample ids are the ``idx`` values of THESE files.
PINNED_ANNOTATION_SHA256: Dict[str, str] = {
    "pointing/general_object_pointing_official.json": "a6ac3801c388ca7b58a1412dc310799a2c342d9f76e76c6f844819e6d28a68b5",
    "pointing/semantic_part_pointing_official.json": "f158e33ad617ce08537dcf9a673a9bc033660bb395213e8f2f29cf17739edd1b",
    "pointing/spatial_relationship_pointing_official.json": "e17c4b9dbc4897ca033c19737c7b0faf19a6cbae893ab35b883bb52c8febcb8f",
    "bbox/general_object_bbox_official.json": "1979040b240a6807e39a1b1cde800d3b4b87f562e513f0ff9ac7223a1f89f7ac",
    "bbox/semantic_part_bbox_official.json": "ff213b1d2ed6c6da13ff203a7be891dc3ff7f9d9d6f9374c0b6bb5e6cb71ce1f",
    "bbox/spatial_relationship_bbox_official.json": "13e4d8e453afe5bb6accd2857d916679c95a9260f3d17ee3b4031d719b906cd5",
    "trajectory/gripper_trajectory_official.json": "f2921ffce22717d386b3bc404c9cd1da608386e6a4a246764258f3de138720dd",
    "trajectory/human_hand_trajectory_official.json": "128af6fbc3b6748ac777b50fb833475e1d60c99703ea8aba9694960fb7838144",
    "trajectory/object_trajectory_official.json": "ad34cca6161a481f541036810ba50048c1ca33162ea209a61541b28f8afafc1f",
    "spatial_reasoning/object_localization_official.json": "6dae2d51e8f55d7f4bfa0d815259c349230e44c330a49252971b288f13468dd9",
    "spatial_reasoning/path_planning_official.json": "7efd4c4a5a14360f89d4f35407a9c5edef8f955c4e0e77ea133d613f8a02bc79",
    "spatial_reasoning/relative_direction_official.json": "dac76697417a6899447cd3e6c8782cd488c9d534fecb0eef3f9e36381a4dad56",
    "task_planning/next_action_prediction_official.json": "f1ef88d196eae1c5695ec3a99abd1ed4b4a6fdcada48811a5cf9b63fd10d18f3",
    "task_planning/task_progress_reasoning_official.json": "f7a34ee75b702b9e5f4c413b6da254d3d3bf5ce75eadfcff10b3ff1f2e455cda",
    "long_horizon/vqa_all_episodes.json": "4e771183f56407b15774d547edd47192cfe18e279c377f85a929a5a4a57d430d",
}
EXPECTED_ITEMS = 4468
CATEGORIES = ["pointing", "bbox", "trajectory", "spatial_reasoning", "task_planning", "long_horizon"]
ANSWER_TYPES = ["letter", "point", "box"]
MEDIA_TYPES = ["image", "video", "video+image"]
LONG_HORIZON = "long_horizon"
LONG_HORIZON_ROW_CATEGORIES = ("task planning", "spatial reasoning", "perception")     # the ``category`` values of that file
UNSPECIFIED_SKILL = "unspecified"                # a long-horizon row with an empty ``subcategory``
MAX_FRAMES = 32                                  # entries of ``images`` per item, at most
DECLARED_VIDEO_MAX_FPS = 4.0                     # the dataset configs' extraction cap (bear*.json)
CACHE_FRAME_TOLERANCE = 2                        # |cached frames - cap x duration| above this: the cache is not this clip's
LOWRES_SHORT_EDGE = 480                          # lowres = smallest short edge of the item's media below this many pixels
MASK_THRESHOLD_OFFICIAL = 0                      # official: mask value > 0
MASK_THRESHOLD_SENSITIVITY = 127                 # ``score_gt127``: mask value > 127
FINGERPRINT_BYTES = 1 << 16                      # a clip's fingerprint: its size and its first and last 64 KiB
SHOWN_LONG_EDGE = 768                            # long edge of the images both arms are shown (config.image_max_long_edge)
TARGET_VIEWS = ["full_both", "cropped"]          # the target mask lies inside both arms' centre crops / is cut by one

LETTER_PROMPT = "Answer with the option's letter from the given choices directly."
POINT_PROMPT = (
    "Answer with one point on the target, formatted as (x, y), where x is the horizontal coordinate (left to right) and y is "
    "the vertical coordinate (top to bottom). Both x and y must be normalized to the range [0, 1] as floating-point values, "
    "indicating the relative position of the point within the image."
)
BOX_PROMPT = (
    "Answer with one bounding box of the target, formatted as (x1, y1, x2, y2), where (x1, y1) is the top-left corner and "
    "(x2, y2) is the bottom-right corner of the bounding box, x is the horizontal coordinate (left to right) and y is the "
    "vertical coordinate (top to bottom). All coordinates must be normalized to the range [0, 1] as floating-point values, "
    "indicating the relative bounding box location within the image."
)
ANSWER_PROMPTS: Dict[str, str] = {"letter": LETTER_PROMPT, "point": POINT_PROMPT, "box": BOX_PROMPT}
MEDIA_NOTE = ("All images except the last one are frames of the video, in temporal order. The last image is a separate still "
              "image, not a frame of the video; it shows the current observation.")
# The other declared integer convention of each one (``score_other_integer``).
OTHER_INTEGER_FORMAT: Dict[str, str] = {"relative_1000": "absolute_shown", "absolute_shown": "relative_1000"}

# ── letter extraction: the shared section of spatial_agent/evals/embspatial.py (_LETTERS .. resolve_choice) with ONE change ──
# The change is one statement in _final_snippet: a trailing unterminated "\boxed{" that follows another box is dropped, and
# the last complete box is the answer, unless the text before that fragment holds a "}" that closes nothing (the mark of the
# CoT entrypoint's box strip, after which the fragment is the reply's real last box). A raw reply that was cut inside a later
# box is thereby read like its stripped form. Every other statement is embspatial.py's; only the docstrings of
# _final_snippet and extract_letter were reworded for the rule.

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
    "boxed_fragment" (content of a trailing unterminated ``\\boxed{``) or "plain" (no box: the whole text).
    A trailing unterminated ``\\boxed{`` that follows another ``\\boxed{`` of the same text is read only when it holds a
    letter AND the text before it holds a "}" that closes nothing. That brace is the mark of the CoT entrypoint's greedy strip
    (the text from the first "\\boxed{" to the last "}" of the reply), which leaves "A} .. \\boxed{B} .., but on reflection
    \\boxed{C" of a three-box reply: there the fragment is the reply's real last box and wins over the earlier ones. Without
    such a brace the text is a raw reply that was cut inside a later box ("\\boxed{B} Actually \\boxed{A"): its strip ends
    at the last "}" and never sees the fragment, so the fragment is dropped and the last complete box is the answer on both
    paths. A letterless trailing fragment after a complete box ("\\boxed{D} ... I'll write \\boxed{") is ignored in favour
    of that box in either case; a lone unterminated box (a reply cut inside its only box, or what the strip leaves of a
    two-box reply: "A} .., but on reflection \\boxed{C") is read as it stands; empty boxes ("\\boxed{}", a bare trailing
    "\\boxed{") are cut off as noise, so the text before them is read.
    Text without any box that holds a stray unmatched "}" -- the remnant the greedy strip leaves when prose after the box
    holds a brace pair: "\\boxed{B}. Wait, the answer is C {x}" -> "B}. Wait, the answer is C {x" -- is cut at that brace
    (brace-balanced from the start, so "\\text{Square}}. Not Manhattan {x" keeps "Square" whole) and the part before it is
    the box's content (kind "boxed"), so the prose after it is ignored exactly as the agent path ignores prose after its box.
    Punctuation is normalised and TeX wrappers removed first, so "\\text{C}" (CoT path, box already stripped by the
    entrypoint) and "\\boxed{\\text{C}}" (agent path, raw) both yield "C"."""
    s = _unwrap_tex(_normalise(prediction or ""), peel_boxed=False)
    spans = _boxed_spans(s)
    if len(spans) > 1 and not spans[-1][3] and _unmatched_close(s[:spans[-1][0]]) < 0:
        spans = spans[:-1]                                 # a raw reply cut inside a later box: the last complete box is the answer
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
    unterminated "\\boxed{X" fragment, where ``_final_snippet`` reads one) is inspected (rule prefixed "boxed:" /
    "boxed_fragment:"), and a box without a letter yields ("", "boxed_no_letter"). ``choices`` (optional) enables the
    option-aware rules: "the answer is A basket" -> the option "basket"; "A The microwave is above the drawer." is unparsed
    when that sentence is not option A; the unique-letter rule counts only the item's letters."""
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

# ── end of the shared letter-extraction section ──────────────────────────────────────────────────────────────────────

_NUMBER = r"[-+]?\d+\.?\d*"                       # the number pattern of pointing_common's tuple reader
# Four numbers inside one pair of round or square brackets, optionally grouped as two corner pairs: "(x1, y1, x2, y2)",
# "[x1, y1, x2, y2]", "[(x1, y1), (x2, y2)]". Five or more numbers in one bracket are not a box.
_QUAD_RE = re.compile(r"[\(\[]\s*[\(\[]?\s*(" + _NUMBER + r")\s*,\s*(" + _NUMBER + r")\s*[\)\]]?\s*,\s*[\(\[]?\s*("
                      + _NUMBER + r")\s*,\s*(" + _NUMBER + r")\s*[\)\]]?\s*[\)\]]")
# An answer text that is nothing but numbers and separators: "0.43, 0.52", "0.1 0.2 0.5 0.6", "430; 520".
_BARE_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_BARE_NUMBER_RE = re.compile(_BARE_NUMBER)
_BARE_NUMBERS_RE = re.compile(r"\s*" + _BARE_NUMBER + r"(?:(?:\s*[,;]\s*|\s+)" + _BARE_NUMBER + r")*\s*")
_NOT_BARE_RE = re.compile(r"[^0-9+\-.,;\s]")
MAX_BARE_CHARS = 256                             # a longer text is not a bare pair or quadruple
# A decimal written with a leading dot (".43"): a dot before a digit that does not follow a digit, a letter, "_", another
# dot or a closing bracket (so "0.5", "v1.5", "fig.3", "(1, 2).5" and "..5" stay as they are).
_LEADING_DOT_RE = re.compile(r"(?<![0-9A-Za-z_.)\]}])\.(?=\d)")
# A leading option label: "B", "B.", "(b)", "B:" -- a letter that is not glued to a word.
_LEADING_LABEL_RE = re.compile(r"\(?\s*(" + _LCI + r")\s*[\)\.\:\-\,\;]?(?![A-Za-z0-9])")


# ── scorer frame ─────────────────────────────────────────────────────────────

def arm_frame_from_env() -> Tuple[str, str, str]:
    """(arm, shown grid, integer convention) from the environment. ValueError unless both variables are set explicitly and
    form one of the declared pairs of ``pointbench.ARM_FRAMES`` -- there is no default (module docstring, "Frame of an
    answer")."""
    legal = " or ".join(f"{SHOWN_GRID_ENV}={g} with {COORD_FORMAT_ENV}={f} ({arm.replace('_', '-')} arm)" for arm, (g, f) in ARM_FRAMES.items())
    grid, fmt = os.environ.get(SHOWN_GRID_ENV), os.environ.get(COORD_FORMAT_ENV)
    missing = [name for name, value in ((SHOWN_GRID_ENV, grid), (COORD_FORMAT_ENV, fmt)) if value is None]
    if missing:
        raise ValueError(
            f"BEAR: {' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set. Point and box answers are mapped back "
            f"through the image one arm was shown, so {SHOWN_GRID_ENV} and {COORD_FORMAT_ENV} must both be set explicitly, to one "
            f"of the declared pairs: {legal}. Build one loader per arm.")
    pair = (str(grid).strip().lower(), str(fmt).strip().lower())
    for arm, declared in ARM_FRAMES.items():
        if pair == declared:
            return arm, pair[0], pair[1]
    raise ValueError(f"BEAR: {SHOWN_GRID_ENV}={grid!r} with {COORD_FORMAT_ENV}={fmt!r} is not a declared pair. Legal: {legal}. "
                     f"Build one loader per arm.")


def point_to_original(x: float, y: float, fmt: str, width: int, height: int, grid: str) -> Point:
    """A parsed pair -> pixels of the stored image for the arm that was shown ``grid`` and writes integers as ``fmt``. A
    normalized pair (``pointbench.is_normalized``) is a fraction of the arm's crop: x0 + x * crop width, which for an
    uncropped image is the official x * W. Any other pair follows the arm's integer convention (``crosspointbench.to_original``)."""
    if is_normalized(x, y):
        x0, y0, cw, ch, _sw, _sh = shown_frame(width, height, grid=grid)
        return x0 + x * cw, y0 + y * ch
    return to_original(x, y, fmt, width, height, grid=grid)


def quad_is_normalized(quad: Sequence[float]) -> bool:
    """The pair rule of ``pointbench.is_normalized`` for the four numbers of a box, decided for the box as a whole: all in
    [0, 1], or all absolute values at most ``NORMALIZED_REACH`` with a fractional part in at least one of them (a box that
    reaches beyond the crop). A pixel box with a corner at (0, 1) therefore stays a pixel box."""
    if all(0.0 <= v <= 1.0 for v in quad):
        return True
    if not all(abs(v) <= NORMALIZED_REACH for v in quad):
        return False
    return any(v != math.floor(v) for v in quad)


def quad_to_original(quad: Sequence[float], fmt: str, width: int, height: int, grid: str) -> Quad:
    """A parsed box (x1, y1, x2, y2) -> its two corners in pixels of the stored image (see ``point_to_original``)."""
    if quad_is_normalized(quad):
        x0, y0, cw, ch, _sw, _sh = shown_frame(width, height, grid=grid)
        return x0 + quad[0] * cw, y0 + quad[1] * ch, x0 + quad[2] * cw, y0 + quad[3] * ch
    a = to_original(quad[0], quad[1], fmt, width, height, grid=grid)
    b = to_original(quad[2], quad[3], fmt, width, height, grid=grid)
    return a[0], a[1], b[0], b[1]


# ── the official rules on the stored frame ───────────────────────────────────

def load_mask(path: str) -> np.ndarray:
    """The target mask as the official scorer reads it: ``Image.open(path).convert("L")`` -> uint8 array (H, W)."""
    with Image.open(path) as im:
        return np.array(im.convert("L"))


def point_hit(mask: np.ndarray, x: float, y: float, threshold: int = MASK_THRESHOLD_OFFICIAL) -> bool:
    """Official ``point_in_mask`` for a point in pixels of the stored image: the pixel (floor(x), floor(y)) must lie inside
    the image and its mask value must exceed ``threshold``. (The official int() equals floor for the non-negative values it
    can receive; floor keeps a point between -1 and 0 outside the image.) Non-finite coordinates miss."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    h, w = mask.shape[:2]
    xi, yi = math.floor(x), math.floor(y)
    if xi < 0 or xi >= w or yi < 0 or yi >= h:
        return False
    return bool(mask[yi, xi] > threshold)


def box_iou(mask: np.ndarray, quad: Sequence[float], threshold: int = MASK_THRESHOLD_OFFICIAL) -> float:
    """Official ``bbox_iou`` for a box given by two corners in pixels of the stored image: corners truncated to integers and
    clamped to the image, 0.0 when x2 <= x1 or y2 <= y1, else the IoU of the filled box (rows y1..y2 and columns x1..x2,
    both ends included) with the mask region (value > ``threshold``). Non-finite coordinates score 0."""
    if not all(math.isfinite(v) for v in quad):
        return 0.0
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in quad)
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    target = mask > threshold
    inter = int(np.count_nonzero(target[y1:y2 + 1, x1:x2 + 1]))
    union = (y2 - y1 + 1) * (x2 - x1 + 1) + int(np.count_nonzero(target)) - inter
    return float(inter / union) if union else 0.0


# ── reading an answer ────────────────────────────────────────────────────────

def answer_texts(prediction: str) -> List[Tuple[str, str]]:
    """The answer texts of a reply, LAST FIRST, as (text, where): the contents of its answer boxes (where = boxed /
    boxed_fragment / brace_remnant), or the reply itself when it has none (where = plain, or boxed when the reply was nothing
    but wrapper boxes). Built on pointbench's box reading, which returns the same texts for a raw reply and for what the
    no-tool entrypoint's strip leaves of it, outside its two declared classes (module docstring, "Limits of the two-path
    agreement"). May raise ``pointbench.DegenerateReply``: boxes nested beyond the bound, where a first box that is never
    closed counts as a level of the raw reply only."""
    text, peeled = peel_wrappers(str(prediction))
    boxes = answer_boxes(text)
    if boxes:
        return list(reversed(boxes))
    return [(unboxed_text(text), "boxed" if peeled else "plain")]


def letters_named(text: str, choices: Sequence[str]) -> int:
    """How many distinct option letters of a question an answer text names (the letters from A to the question's last
    option). Counted: a capital that stands alone (``_STANDALONE_RE``), and a lower-case letter in a position where the
    letter section reads one -- in round brackets ("(b)"), before one of the delimiters of its leading-label rule
    (") . : - , ; }" not followed by a letter or digit: "b)", "b.", "b,"), or as the last token of the text ("a, b",
    "the answer is b") -- and not glued to a word. So "(a) or (b)", "a, b", "b) c)" and "A (c)", which the section credits
    to one letter, count 2 like "A, B". A lower-case letter anywhere else ("a curved path", "(b) rather than c here") is
    not counted: it cannot be told from a word. The text is what the letter section reads of it (``_final_snippet``:
    normalised, TeX wrappers removed), with markdown marks and quotes blanked as in ``_letter_from_plain``. A leading label
    followed by the text of its own option ("B. Green Arrow", "(b) green arrow") counts as that letter alone, so a letter
    inside that option's text is not counted. 0 for a text that names no letter (an option text without its label), 1 for
    a plain answer, 2 or more for an answer that names several options ("A, B, C", "A (or B)", "A. Red Arrow or B. Green
    Arrow", "C is correct because option A is too far."). The count is a flag for hand reading and for a sensitivity; it
    does not change which letter is read. A capital "A" used as an article is counted like any standalone A."""
    own = _LETTERS[:len(choices)] if choices else _LETTERS
    s = re.sub(r"[\*_`\"']+", " ", _final_snippet(text)[0]).strip()
    named = set()
    m = _LEADING_LABEL_RE.match(s)
    if m and choices:
        i = _LETTERS.find(m.group(1).upper())
        words = re.findall(r"[A-Za-z0-9]+", _normalise(choices[i])) if 0 <= i < len(choices) else []
        if words:
            own_text = re.match(r"[\W_]*" + r"[\W_]+".join(re.escape(w) for w in words) + r"(?![A-Za-z0-9])", s[m.end():], re.IGNORECASE)
            if own_text:
                named.add(_LETTERS[i])
                s = s[m.end() + own_text.end():]
    named.update(x.group(0) for x in _STANDALONE_RE.finditer(s) if x.group(0) in own)
    low = "[" + own.lower() + "]"                                # the same letters, lower case
    lower_named = (r"\(\s*(" + low + r")\s*\)"                   # "(b)"
                   r"|(?<![A-Za-z0-9])(?<![A-Za-z0-9][-'’])(" + low + r")"
                   r"(?:\s*[\)\.\:\-\,\;\}](?![A-Za-z0-9])|(?=[\s\.\!\)\,]*$))")      # "b)", "b.", "b," .. / the last token
    named.update((x.group(1) or x.group(2)).upper() for x in re.finditer(lower_named, s))
    return len(named)


def read_letter(prediction: str, choices: List[str]) -> Dict[str, Any]:
    """Model text -> {"letter", "rule", "n_answer_texts", "answers_disagree", "letters_named"}. The letter comes from the
    LAST answer text, read by the copied letter section (``resolve_choice``: letter rules, then the exact text of one
    option); rule = "<where>:<section rule>", "unparsed" or "unparsed:degenerate". ``answers_disagree``: the reply holds
    several answer texts and they do not all name the same letter. ``letters_named``: the number of distinct option letters
    that the last answer text names (``letters_named``)."""
    out = {"letter": "", "rule": "unparsed", "n_answer_texts": 0, "answers_disagree": False, "letters_named": 0}
    if not prediction:
        return out
    try:
        texts = answer_texts(prediction)
        out["n_answer_texts"] = sum(1 for content, _where in texts if content.strip())
        read = []
        for content, where in texts:
            content = content.strip()
            normalise_answer(content)                       # the reading bounds of pointbench; the result is not used
            letter, rule = resolve_choice(content, choices)
            read.append((letter, f"{where}:{rule}" if letter else "unparsed"))
        named = letters_named(texts[0][0].strip(), choices)
    except (DegenerateReply, RecursionError, OverflowError):
        out["rule"] = DEGENERATE_RULE
        return out
    out["letter"], out["rule"] = read[0]
    out["answers_disagree"] = len({letter for letter, _rule in read if letter}) > 1
    out["letters_named"] = named
    return out


def bare_numbers(text: str, n: int) -> Optional[Tuple[float, ...]]:
    """The n numbers of a text that consists of exactly n numbers and separators (commas, semicolons, whitespace) and of
    nothing else -- no bracket, word, unit or sign of its own; None for any other text. "0.43, 0.52" -> (0.43, 0.52)."""
    if len(text) > MAX_BARE_CHARS or _NOT_BARE_RE.search(text) or not _BARE_NUMBERS_RE.fullmatch(text):
        return None
    values = _BARE_NUMBER_RE.findall(text)
    return tuple(float(v) for v in values) if len(values) == n else None


def _points_of_text(content: str) -> Tuple[List[Point], str]:
    """One answer text -> (its points, "<how>:<notation>"): the point of a text that is nothing but two numbers
    ("bare:pair"), else pointbench's reading of that text (``read_answer``: tuples, JSON, XML, the list choice). A leading-dot
    decimal is completed first. Raises ``DegenerateReply`` beyond a reading bound."""
    text = _LEADING_DOT_RE.sub("0.", content.strip())
    pair = bare_numbers(normalise_answer(text), 2)
    if pair is not None:
        return [(pair[0], pair[1])], "bare:pair"
    read = read_answer(text)
    if read["rule"] == DEGENERATE_RULE:
        raise DegenerateReply("answer text beyond a reading bound")
    return list(read["points"]), f"{read['how']}:{read['notation']}"


def _boxes_of_text(content: str) -> Tuple[List[Quad], str]:
    """One answer text -> (its boxes, how): the box of a text that is nothing but four numbers ("bare_quad"), else every
    bracketed quadruple of it (``_QUAD_RE``, "quad"), in the numbers as written. A leading-dot decimal is completed first.
    Raises ``DegenerateReply`` beyond a reading bound."""
    text = normalise_answer(_LEADING_DOT_RE.sub("0.", content.strip()))
    quad = bare_numbers(text, 4)
    if quad is not None:
        return [(quad[0], quad[1], quad[2], quad[3])], "bare_quad"
    return [tuple(float(v) for v in m) for m in _QUAD_RE.findall(text)], "quad"


def _read_last(prediction: str, of_text) -> Dict[str, Any]:
    """The walk shared by ``read_points`` and ``read_boxes``: the answer texts of the reply LAST FIRST; the first one that
    holds an answer (``of_text``) is the reading. The answer texts before it are read only for ``answers_disagree`` (some
    other answer text holds a different answer); one of those beyond a reading bound counts as holding none."""
    out: Dict[str, Any] = {"answers": [], "rule": "unparsed", "n_answer_texts": 0, "answers_disagree": False}
    if not prediction:
        return out
    earlier: List[Tuple[str, str]] = []
    try:
        texts = answer_texts(prediction)
        out["n_answer_texts"] = sum(1 for content, _where in texts if content.strip())
        for k, (content, where) in enumerate(texts):
            found, how = of_text(content)
            if found:
                out["answers"], out["rule"], earlier = found, f"{where}:{how}", texts[k + 1:]
                break
    except (DegenerateReply, RecursionError, OverflowError):
        out["rule"] = DEGENERATE_RULE
        return out
    seen = {tuple(out["answers"])}
    for content, _where in earlier:
        try:
            found, _how = of_text(content)
        except (DegenerateReply, RecursionError, OverflowError):
            continue
        if found:
            seen.add(tuple(found))
    out["answers_disagree"] = len(seen) > 1
    return out


def read_points(prediction: str) -> Dict[str, Any]:
    """Model text -> {"points": [(x, y), ...], "rule", "n_answer_texts", "answers_disagree"}: the points of the last answer
    text that holds one, in the numbers as written -- pointbench's reading of that text, or the one point of a text that
    is nothing but two numbers. rule = "<where>:<how>:<notation>" (how = list / all / bare), "unparsed" or
    "unparsed:degenerate". ``answers_disagree``: another answer text of the reply holds different points."""
    out = _read_last(prediction, _points_of_text)
    out["points"] = out.pop("answers")
    return out


def read_boxes(prediction: str) -> Dict[str, Any]:
    """Model text -> {"boxes": [(x1, y1, x2, y2), ...], "rule", "n_answer_texts", "answers_disagree"}: every box of the last
    answer text that holds one, in the numbers as written -- its bracketed quadruples (``_QUAD_RE``), or the one box of a
    text that is nothing but four numbers. rule = "<where>:quad", "<where>:bare_quad", "unparsed" or "unparsed:degenerate".
    ``answers_disagree``: another answer text of the reply holds different boxes."""
    out = _read_last(prediction, _boxes_of_text)
    out["boxes"] = out.pop("answers")
    return out


# ── frames ───────────────────────────────────────────────────────────────────

def uniform_frame_positions(n: int, k: int = MAX_FRAMES) -> List[int]:
    """Positions (into a list of n extracted frames) of the frames kept: all n when n <= k, else the k inclusive-uniform
    positions round(i * (n - 1) / (k - 1)), i = 0..k-1 (Python round); first and last cached frame included."""
    if n <= k:
        return list(range(n))
    if k <= 1:
        return [0][:max(k, 0)]
    return [round(i * (n - 1) / (k - 1)) for i in range(k)]


def frame_cache_dir(video_path: str, cap: float) -> str:
    """The cache directory of a clip's frames at ``cap`` frames per second: the shared location with the cap in its name."""
    return f"{default_video_frame_cache_dir(video_path)}.fps{cap:g}"


def clip_fingerprint(path: str) -> str:
    """sha256 over a clip's size and its first and last ``FINGERPRINT_BYTES`` bytes: equal for byte-identical copies."""
    size = os.path.getsize(path)
    h = hashlib.sha256(str(size).encode("ascii"))
    with open(path, "rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        if size > 2 * FINGERPRINT_BYTES:
            f.seek(size - FINGERPRINT_BYTES)
        h.update(f.read(FINGERPRINT_BYTES))
    return h.hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── sample ───────────────────────────────────────────────────────────────────

@dataclass
class BEARSample(BaseBenchmarkSample):
    """One BEAR question. ``images`` holds the image of an image question from the start; the frames of a clip are added by
    ``ensure_frames_loaded`` (video frames first, the observation image of a video + image question last). ``video`` /
    ``fps`` / ``total_video_frames`` / ``duration_sec`` / ``frame_indices`` stay None on image questions, so the entrypoints
    treat them as still images."""

    choices: List[str] = field(default_factory=list)     # option texts in letter order (letter questions), else empty
    category: str = ""                 # pointing | bbox | trajectory | spatial_reasoning | task_planning | long_horizon
    skill: str = ""
    answer_type: str = ""              # letter | point | box
    media_type: str = ""               # image | video | video+image
    official_category: str = ""        # the row's ``category`` value
    episode_id: str = ""               # long_horizon only
    idx: int = -1                      # the row's ``idx``
    annotation_file: str = ""
    question_text: str = ""            # the row's question, outer whitespace stripped
    n_options: int = 0
    answer_index: int = -1
    gold_text: str = ""
    image_file: str = ""               # relative to the data directory ("" when the question has no image)
    video_file: str = ""
    mask_file: str = ""
    mask_path: str = ""
    still_images: List[str] = field(default_factory=list)   # absolute path of the question's image, if any
    image_size: str = ""               # "WxH" of the stored image
    video_size: str = ""               # "WxH" of the clip (MP4 header)
    size: Tuple[int, int] = (0, 0)     # (width, height) of the stored image of a point / box question
    short_edge: int = 0                # the smallest short edge of the item's media
    lowres: bool = False               # short_edge < LOWRES_SHORT_EDGE
    clip_frames: int = 0
    clip_duration_s: float = 0.0
    clip_fps: float = 0.0
    cluster: str = ""                  # the shared-media cluster: the smallest sample id of its component
    cluster_recording: str = ""        # ``cluster`` joined over clips that share their first extracted frame (see the loader)
    media_keys: List[str] = field(default_factory=list)     # content identities of the item's media (and its episode)
    # video fields read by the entrypoints (None on image questions)
    video: Optional[str] = None
    frame_indices: Optional[List[int]] = None
    fps: Optional[float] = None
    total_video_frames: Optional[int] = None
    duration_sec: Optional[float] = None
    _bench_ref: Any = field(default=None, repr=False)
    _frames_loaded: bool = field(default=False, repr=False)

    def ensure_frames_loaded(self) -> None:
        """Extract (or read from the cache) the clip's frames on first access; a still-image question needs nothing."""
        if self._frames_loaded:
            return
        if not self.video:
            self._frames_loaded = True
            return
        if self._bench_ref is None:
            raise RuntimeError(f"BEAR: sample {self.sample_id} has a clip but no loader to extract its frames")
        frames, indices, fps, total = self._bench_ref._extract_frames(self.video, MAX_FRAMES - len(self.still_images))
        self.images = list(frames) + list(self.still_images)
        # The clip's frame count is the MP4 header's: the shared probe derives its count from a rounded duration and can be
        # one frame short. (Never below a listed index, so the list stays strictly increasing.)
        n_clip = max(int(total), int(self.clip_frames), (max(int(i) for i in indices) + 1) if indices else 0)
        # the observation image is not a frame of the clip: its index is the clip's frame count, one past the last frame
        self.frame_indices = list(indices) + [n_clip + i for i in range(len(self.still_images))]
        self.fps = fps
        self.total_video_frames = n_clip
        self.duration_sec = float(self.clip_duration_s) if self.clip_duration_s else (n_clip / fps if fps else 0.0)
        self._frames_loaded = True


def skill_of_subcategory(subcategory: str) -> str:
    """The skill name of a long-horizon row: its ``subcategory`` with blanks as underscores; "unspecified" when empty."""
    s = re.sub(r"\s+", "_", str(subcategory or "").strip().lower())
    return s or UNSPECIFIED_SKILL


class BEARBench(BaseBenchmark):
    """BEAR loader (six categories, three answer types, 32-frame policy) and scorer (one loader per arm when point or box
    questions are loaded; see "Frame of an answer")."""

    data_specific_prompt = ""          # every question carries the answer-format sentence of its answer type

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None):
        from spatial_agent.config import get_config
        self._config = get_config()    # video_max_fps / video_frame_resize_short_edge for the extraction, sample_ids
        self.scorer_arm: Optional[str] = None
        self.shown_grid: Optional[str] = None
        self.coord_format: Optional[str] = None
        self.annotation_sha256: "OrderedDict[str, str]" = OrderedDict()
        self.records: List[Dict[str, Any]] = []            # every row of every annotation file, parsed
        self.clip_info: Dict[str, Dict[str, Any]] = {}     # video_file -> MP4 header facts
        self._mask_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self.recording_clips_without_cache = 0            # clips of the scored questions that had no frame cache (``cluster_recording``)
        self._samples: List["BEARSample"] = []             # every loaded sample (``data`` may be narrowed by a caller)
        self._scored_ids: Optional[set] = None             # the active config's sample_ids, when it pins any
        self._first_frame_sha: Dict[str, str] = {}         # clip path -> sha256 of its first cached frame
        self._recording_signature: Optional[Tuple[str, ...]] = None
        super().__init__(data_path, question_type)

    # ── frames ───────────────────────────────────────────────────────────

    def _extract_frames(self, video_path: str, max_frames: int = MAX_FRAMES):
        """Frames of a clip through the shared ffmpeg extraction at the declared cap, cached next to the clip, then the
        inclusive-uniform min(max_frames, n) of them. A first extraction is written into a private directory and published
        with one rename, so concurrent workers never read a half-written cache. Raises instead of returning without frames."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"BEAR clip not found: {video_path}")
        cap = getattr(self._config, "video_max_fps", None)
        if not cap or float(cap) != DECLARED_VIDEO_MAX_FPS:
            raise ValueError(f"BEAR: config.video_max_fps is {cap!r}; the declared extraction cap is {DECLARED_VIDEO_MAX_FPS:g} "
                             f"(set by the dataset configs bear*.json). Frames are not extracted under another cap.")
        resize = getattr(self._config, "video_frame_resize_short_edge", None)
        if resize:
            raise ValueError(f"BEAR: config.video_frame_resize_short_edge is {resize!r}; frames are kept at the clip's size")
        cache_dir = frame_cache_dir(video_path, float(cap))
        meta = os.path.join(cache_dir, "meta.json")
        if not os.path.exists(meta):
            private = f"{cache_dir}.tmp-{os.getpid()}-{uuid.uuid4().hex[:12]}"
            frames, _idx, _fps, _total = extract_video_frames(video_path, private, video_max_fps=float(cap))
            if not frames or os.path.dirname(frames[0]) != private:
                shutil.rmtree(private, ignore_errors=True)
                raise RuntimeError(f"BEAR: no frames extracted from {video_path} (ffmpeg failure, or {os.path.dirname(cache_dir)} "
                                   f"is not writable)")
            try:
                os.rename(private, cache_dir)                 # atomic; fails when another worker has published the cache
            except OSError:
                shutil.rmtree(private, ignore_errors=True)    # this worker's own copy
                if not os.path.exists(meta):
                    raise RuntimeError(f"BEAR: {cache_dir} exists without meta.json (an interrupted extraction by another "
                                       f"program); remove that directory and retry")
        # the published cache is read here, never re-extracted in place (the shared helper would rewrite an incomplete one)
        with open(meta, encoding="utf-8") as f:
            cached = json.load(f)
        names = list(cached.get("frame_files") or [])
        n = len(names)
        info = self.clip_info.get(os.path.relpath(video_path, self.data_path)) or read_mp4_video_info(video_path)
        expected = float(cap) * float(info["duration_s"])
        if not n or abs(n - expected) > CACHE_FRAME_TOLERANCE:
            raise RuntimeError(f"BEAR: {cache_dir} holds {n} frames for a {info['duration_s']:.2f}-s clip ({expected:.1f} expected "
                               f"at {float(cap):g} fps); the cache does not belong to this clip")
        frame_indices = list(cached.get("frame_indices") or [])
        pos = uniform_frame_positions(n, max_frames)
        kept = [os.path.join(cache_dir, names[p]) for p in pos]
        gone = [p for p in kept if not os.path.exists(p)]
        if gone:
            raise RuntimeError(f"BEAR: the frame cache {cache_dir} is incomplete ({os.path.basename(gone[0])} is missing)")
        kept_idx = [int(frame_indices[p]) for p in pos] if len(frame_indices) == n else pos
        return kept, kept_idx, float(cached["fps"]), int(cached.get("total_video_frames", n))

    # ── recording-level clusters ─────────────────────────────────────────

    @staticmethod
    def _first_cached_frame_sha256(cache_dir: str) -> Optional[str]:
        """sha256 of the first frame of a published frame cache; None when the cache cannot be read."""
        try:
            with open(os.path.join(cache_dir, "meta.json"), encoding="utf-8") as f:
                names = list(json.load(f).get("frame_files") or [])
            return file_sha256(os.path.join(cache_dir, names[0])) if names else None
        except (OSError, ValueError):
            return None

    def refresh_recording_clusters(self) -> int:
        """Set ``cluster_recording`` on every loaded sample from the frame caches on disk and return the number of clips of
        the scored questions that have no cache. Two clusters are joined when clips of scored questions in them have a
        byte-identical first cached frame (the extraction is deterministic, so cuts of one recording that share their
        start share that frame). Scored questions = the active config's ``sample_ids`` among the loaded ones, else every
        loaded question; clips of other questions and clips without a cache join nothing. The name of a joined cluster is
        its smallest ``cluster`` name. Cheap when nothing changed: the caches are only looked at again when the set of
        cached clips differs from the last call."""
        scope = [s for s in self._samples if s.video and (self._scored_ids is None or s.sample_id in self._scored_ids)]
        cached: Dict[str, str] = {}
        for video in sorted({s.video for s in scope}):
            cache_dir = frame_cache_dir(video, DECLARED_VIDEO_MAX_FPS)
            if os.path.exists(os.path.join(cache_dir, "meta.json")):
                cached[video] = cache_dir
        signature = tuple(sorted({s.video for s in scope})) + ("|",) + tuple(sorted(cached))
        if signature == self._recording_signature:
            return self.recording_clips_without_cache
        todo = [v for v in cached if v not in self._first_frame_sha]
        if todo:
            with ThreadPoolExecutor(max_workers=8) as pool:        # IO-latency bound on a network filesystem
                for video, digest in zip(todo, pool.map(lambda v: self._first_cached_frame_sha256(cached[v]), todo)):
                    if digest:
                        self._first_frame_sha[video] = digest
        missing = sum(1 for v in {s.video for s in scope} if v not in cached or v not in self._first_frame_sha)
        parent: Dict[str, str] = {}

        def find(a: str) -> str:
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for s in scope:
            digest = self._first_frame_sha.get(s.video)
            if digest:
                ra, rb = find("cluster:" + s.cluster), find("frame:" + digest)
                if ra != rb:
                    parent[ra] = rb
        smallest: Dict[str, str] = {}
        for s in scope:
            root = find("cluster:" + s.cluster)
            if root not in smallest or s.cluster < smallest[root]:
                smallest[root] = s.cluster
        joined = {s.cluster: smallest[find("cluster:" + s.cluster)] for s in scope}
        for s in self._samples:
            s.cluster_recording = joined.get(s.cluster, s.cluster)
        self._recording_signature = signature
        self.recording_clips_without_cache = missing
        return missing

    # ── loading ──────────────────────────────────────────────────────────

    def _wants(self, category: str, skill: str) -> bool:
        if not self._filter:
            return True
        return bool({category, skill, f"{category}/{skill}"} & self._filter)

    def _read_rows(self) -> List[Dict[str, Any]]:
        """Parse and validate the 15 annotation files (pinned by sha256) -> one record per row, in file order."""
        records: List[Dict[str, Any]] = []
        for prefix, rel, category, file_skill, answer_type, row_category in ANNOTATIONS:
            path = os.path.join(self.data_path, rel)
            if not os.path.exists(path):
                raise FileNotFoundError(f"BEAR annotation file not found: {path}. Download the BEAR dataset repository into "
                                        f"{self.data_path}/ (category folders with their *_official.json files and media).")
            with open(path, "rb") as f:
                blob = f.read()
            digest = hashlib.sha256(blob).hexdigest()
            self.annotation_sha256[rel] = digest
            if digest != PINNED_ANNOTATION_SHA256[rel]:
                raise ValueError(
                    f"BEAR: {path} is not the release the sample ids are pinned to (sha256 {digest} instead of "
                    f"{PINNED_ANNOTATION_SHA256[rel]}). Ids, golds, strata and clusters are statements about the pinned files; "
                    f"restore the file, or re-derive the id lists and update PINNED_ANNOTATION_SHA256 to adopt another release.")
            rows = json.loads(blob.decode("utf-8"))
            folder = os.path.dirname(rel)
            seen: set = set()
            for r in rows:
                where = f"{rel} idx {r.get('idx')!r}"
                idx = r.get("idx")
                if not isinstance(idx, int) or idx < 0 or idx in seen:
                    raise ValueError(f"BEAR: {where}: missing, negative or repeated idx")
                seen.add(idx)
                official_category = str(r.get("category", ""))
                if category == LONG_HORIZON:
                    if official_category not in LONG_HORIZON_ROW_CATEGORIES:
                        raise ValueError(f"BEAR: {where}: unexpected category {official_category!r}")
                    skill = skill_of_subcategory(r.get("subcategory", ""))
                    episode = str(r.get("episode_id", "")).strip()
                    if not episode:
                        raise ValueError(f"BEAR: {where}: long-horizon row without episode_id")
                else:
                    if official_category != row_category:
                        raise ValueError(f"BEAR: {where}: category {official_category!r} (expected {row_category!r})")
                    skill, episode = str(file_skill), ""
                question = str(r.get("question", "")).strip()
                if not question:
                    raise ValueError(f"BEAR: {where}: empty question")
                image = str(r.get("image") or "").strip()
                video = str(r.get("video") or "").strip()
                mask = str(r.get("mask") or "").strip()
                if not image and not video:
                    raise ValueError(f"BEAR: {where}: neither image nor video")
                choices: List[str] = []
                gold, answer_index, gold_text = "<mask>", -1, ""
                if answer_type == "letter":
                    options = r.get("options")
                    if not isinstance(options, dict):
                        raise ValueError(f"BEAR: {where}: options is not a mapping")
                    letters = list(options.keys())
                    if not 2 <= len(letters) <= len(_LETTERS) or letters != list(_LETTERS[:len(letters)]):
                        raise ValueError(f"BEAR: {where}: option letters {letters} (2-{len(_LETTERS)} consecutive letters from A expected)")
                    choices = [str(options[k]).strip() for k in letters]
                    if any(not _norm_text(c) for c in choices):
                        raise ValueError(f"BEAR: {where}: empty option text in {choices!r}")
                    gold = str(r.get("gt", "")).strip().upper()
                    if gold not in letters:
                        raise ValueError(f"BEAR: {where}: gt {r.get('gt')!r} is not one of the option letters {letters}")
                    answer_index = letters.index(gold)
                    gold_text = choices[answer_index]
                    if mask:
                        raise ValueError(f"BEAR: {where}: a letter question with a mask")
                else:
                    if not image or not mask or video:
                        raise ValueError(f"BEAR: {where}: a {answer_type} question needs one image and its mask, and no video")
                    if r.get("options") or str(r.get("gt", "")).strip():
                        raise ValueError(f"BEAR: {where}: a {answer_type} question with options or gt")
                records.append({
                    "sample_id": f"{prefix}_{idx:04d}", "annotation_file": rel, "idx": idx, "category": category, "skill": skill,
                    "answer_type": answer_type, "official_category": official_category, "episode_id": episode,
                    "question_text": question, "choices": choices, "answer": gold, "answer_index": answer_index,
                    "gold_text": gold_text,
                    "image_file": os.path.join(folder, image) if image else "",
                    "video_file": os.path.join(folder, video) if video else "",
                    "mask_file": os.path.join(folder, mask) if mask else "",
                    "media_type": "video+image" if (video and image) else ("video" if video else "image"),
                })
        ids = [r["sample_id"] for r in records]
        if len(set(ids)) != len(ids):
            raise ValueError("BEAR: duplicate sample ids")
        if len(records) != EXPECTED_ITEMS:
            raise ValueError(f"BEAR: {len(records)} questions in the annotation files, {EXPECTED_ITEMS} expected")
        return records

    def read_data(self) -> None:
        self.data_path = os.path.abspath(self.data_path)
        if not os.path.isdir(self.data_path):
            raise FileNotFoundError(f"BEAR data not found: {self.data_path}. Download the BEAR dataset repository into it.")
        self._filter = {str(q).strip().lower() for q in (self.question_type_filter or []) if str(q).strip()}
        self.records = self._read_rows()
        known = set(CATEGORIES) | {r["skill"] for r in self.records} | {f"{r['category']}/{r['skill']}" for r in self.records}
        unknown = sorted(self._filter - known)
        if unknown:
            raise ValueError(f"BEAR: question_type entries {unknown} are neither categories {CATEGORIES}, skills nor "
                             f"'<category>/<skill>' pairs")
        wanted = [r for r in self.records if self._wants(r["category"], r["skill"])]

        # every media file of a loaded question must exist
        files = sorted({r[k] for r in wanted for k in ("image_file", "video_file", "mask_file") if r[k]})
        missing = [f for f in files if not os.path.exists(os.path.join(self.data_path, f))]
        if missing:
            raise FileNotFoundError(f"BEAR: {len(missing)} media file(s) of loaded questions are missing under {self.data_path}, "
                                    f"e.g. {missing[:5]}")

        # media facts: stored size of every image and mask, header facts of every clip, content identity of shared files.
        # Images and clips are read for every question of the release, loaded or not, so that the clusters do not depend on
        # the filter; a file that is missing can then only belong to a question that is not loaded, and is left out.
        loaded_files = set(files)

        def on_disk(rel: str) -> bool:
            return rel in loaded_files or os.path.exists(os.path.join(self.data_path, rel))

        images = sorted({r["image_file"] for r in self.records if r["image_file"] and on_disk(r["image_file"])})
        masks = sorted({r["mask_file"] for r in wanted if r["mask_file"]})
        clips = sorted({r["video_file"] for r in self.records if r["video_file"] and on_disk(r["video_file"])})

        def image_facts(rel: str) -> Tuple[int, int, int]:
            p = os.path.join(self.data_path, rel)
            with Image.open(p) as im:
                w, h = im.size
            return int(w), int(h), os.path.getsize(p)

        def clip_facts(rel: str) -> Dict[str, Any]:
            p = os.path.join(self.data_path, rel)
            info = read_mp4_video_info(p)
            info["bytes"] = os.path.getsize(p)
            return info

        with ThreadPoolExecutor(max_workers=8) as pool:            # IO-latency bound on a network filesystem
            image_info = dict(zip(images, pool.map(image_facts, images)))
            mask_info = dict(zip(masks, pool.map(image_facts, masks)))
            self.clip_info = dict(zip(clips, pool.map(clip_facts, clips)))
            # identical files have identical byte size and dimensions, so only such groups are hashed
            groups: Dict[Tuple, List[str]] = {}
            for rel, (w, h, size) in image_info.items():
                groups.setdefault(("image", size, w, h), []).append(rel)
            for rel, info in self.clip_info.items():
                groups.setdefault(("video", info["bytes"], info["frames"], info["width"], info["height"]), []).append(rel)
            shared_images = sorted(rel for key, g in groups.items() if key[0] == "image" and len(g) > 1 for rel in g)
            shared_clips = sorted(rel for key, g in groups.items() if key[0] == "video" and len(g) > 1 for rel in g)
            identity: Dict[str, str] = {}
            for rel, digest in zip(shared_images, pool.map(lambda rel: file_sha256(os.path.join(self.data_path, rel)), shared_images)):
                identity[rel] = f"image:{digest}"
            for rel, digest in zip(shared_clips, pool.map(lambda rel: clip_fingerprint(os.path.join(self.data_path, rel)), shared_clips)):
                identity[rel] = f"video:{digest}"

        def media_keys(r: Dict[str, Any]) -> List[str]:
            """Content identities of a question's media (a file that is unique or missing: its path) and its episode."""
            keys = [identity.get(r[k], f"{kind}:{r[k]}") for k, kind in (("video_file", "video"), ("image_file", "image")) if r[k]]
            return keys + ([f"episode:{r['episode_id']}"] if r["episode_id"] else [])

        # shared-media clusters: connected components over the media identities (and the long-horizon episode) of ALL questions
        parent: Dict[str, str] = {}

        def find(a: str) -> str:
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for r in self.records:
            for k in media_keys(r):
                ra, rb = find("item:" + r["sample_id"]), find(k)
                if ra != rb:
                    parent[ra] = rb
        smallest: Dict[str, str] = {}
        for r in self.records:
            root = find("item:" + r["sample_id"])
            if root not in smallest or r["sample_id"] < smallest[root]:
                smallest[root] = r["sample_id"]

        samples: List[BEARSample] = []
        for r in wanted:
            edges: List[int] = []
            image_size = video_size = ""
            size = (0, 0)
            keys = media_keys(r)
            if r["video_file"]:
                info = self.clip_info[r["video_file"]]
                video_size = f"{info['width']}x{info['height']}"
                edges.append(min(info["width"], info["height"]))
            if r["image_file"]:
                w, h, _size = image_info[r["image_file"]]
                image_size, size = f"{w}x{h}", (w, h)
                edges.append(min(w, h))
            if r["mask_file"] and mask_info[r["mask_file"]][:2] != size:
                raise ValueError(f"BEAR: {r['mask_file']} is {mask_info[r['mask_file']][:2]}, its image {r['image_file']} is {size}")
            info = self.clip_info.get(r["video_file"], {})
            answer_type, media_type = r["answer_type"], r["media_type"]
            question = "\n".join(([MEDIA_NOTE] if media_type == "video+image" else []) + [r["question_text"], ANSWER_PROMPTS[answer_type]])
            image_path = os.path.join(self.data_path, r["image_file"]) if r["image_file"] else ""
            samples.append(BEARSample(
                sample_id=r["sample_id"], question=question, question_type=r["category"],
                images=[image_path] if media_type == "image" else [],
                answer=r["answer"], choices=list(r["choices"]), category=r["category"], skill=r["skill"],
                answer_type=answer_type, media_type=media_type, official_category=r["official_category"],
                episode_id=r["episode_id"], idx=r["idx"], annotation_file=r["annotation_file"], question_text=r["question_text"],
                n_options=len(r["choices"]), answer_index=r["answer_index"], gold_text=r["gold_text"],
                image_file=r["image_file"], video_file=r["video_file"], mask_file=r["mask_file"],
                mask_path=os.path.join(self.data_path, r["mask_file"]) if r["mask_file"] else "",
                still_images=[image_path] if (image_path and media_type != "image") else [],
                image_size=image_size, video_size=video_size, size=size if answer_type != "letter" else (0, 0),
                short_edge=min(edges), lowres=min(edges) < LOWRES_SHORT_EDGE,
                clip_frames=int(info.get("frames", 0)), clip_duration_s=float(info.get("duration_s", 0.0)),
                clip_fps=float(info.get("fps", 0.0)), media_keys=keys, cluster=smallest[find("item:" + r["sample_id"])],
                video=os.path.join(self.data_path, r["video_file"]) if r["video_file"] else None,
                _bench_ref=self,
            ))
        self.data = samples
        self._samples = samples

        # the arm's frame: needed as soon as a point or box question can be scored by this loader
        pinned = {str(i) for i in (getattr(self._config, "sample_ids", None) or [])}
        self._scored_ids = pinned or None
        self.refresh_recording_clusters()
        scored = [s for s in self.data if not pinned or s.sample_id in pinned]
        if any(s.answer_type != "letter" for s in scored):
            self.scorer_arm, self.shown_grid, self.coord_format = arm_frame_from_env()
        else:
            try:
                self.scorer_arm, self.shown_grid, self.coord_format = arm_frame_from_env()
            except ValueError:
                pass                                              # letter questions only: no frame is needed
        long_edge = getattr(self._config, "image_max_long_edge", SHOWN_LONG_EDGE)
        if self.scorer_arm and long_edge != SHOWN_LONG_EDGE:
            raise ValueError(f"BEAR: config.image_max_long_edge is {long_edge!r}; point and box answers are mapped back through "
                             f"images shown at a {SHOWN_LONG_EDGE}-px long edge (crosspointbench.shown_frame)")
        counts = OrderedDict((c, sum(1 for s in self.data if s.category == c)) for c in CATEGORIES)
        arm = (f"{self.scorer_arm.replace('_', '-')} arm (shown grid {self.shown_grid}, integer convention {self.coord_format})"
               if self.scorer_arm else "no arm frame (letter questions only)")
        print(f"[BEARBench] Loaded {len(self.data)} items ({', '.join(f'{c} {n}' for c, n in counts.items() if n)}) in "
              f"{len({s.cluster for s in self.data})} media clusters from {self.data_path}; {sum(1 for s in self.data if s.lowres)} "
              f"with a short edge < {LOWRES_SHORT_EDGE} px; {arm}; {self.recording_clips_without_cache} clip(s) of the scored "
              f"questions without a frame cache (cluster_recording)")

    # ── masks ────────────────────────────────────────────────────────────

    def _mask(self, sample: BEARSample) -> np.ndarray:
        """The decoded target mask (uint8), with a small most-recently-used cache."""
        key = sample.mask_path
        arr = self._mask_cache.pop(key, None)
        if arr is None:
            if not os.path.exists(key):
                raise FileNotFoundError(f"BEAR mask not found: {key}")
            arr = load_mask(key)
        self._mask_cache[key] = arr
        while len(self._mask_cache) > 16:
            self._mask_cache.popitem(last=False)
        return arr

    def mask_facts(self, sample: BEARSample) -> Dict[str, Any]:
        """Facts about a point / box question's target that do not depend on the answer: the share of the image the target
        covers (official threshold and > 127), and for each harness grid the share of the target inside that arm's centre
        crop (``visible``) and the share of the shown image it covers (``chance``: one uniformly random point)."""
        mask = self._mask(sample)
        width, height = sample.size
        target = mask > MASK_THRESHOLD_OFFICIAL
        area = int(np.count_nonzero(target))
        out: Dict[str, Any] = {"area_frac": area / float(width * height),
                               "area_frac_gt127": int(np.count_nonzero(mask > MASK_THRESHOLD_SENSITIVITY)) / float(width * height)}
        for g in SHOWN_GRIDS:
            x0, y0, cw, ch, _sw, _sh = shown_frame(width, height, grid=g)
            inside = int(np.count_nonzero(target[y0:y0 + ch, x0:x0 + cw]))
            out[f"visible_{g}"] = (inside / area) if area else 0.0
            out[f"chance_{g}"] = inside / float(cw * ch)
        return out

    # ── scoring ──────────────────────────────────────────────────────────

    def _require_arm(self, sample: BEARSample) -> None:
        if not self.scorer_arm:
            raise RuntimeError(f"BEAR: {sample.sample_id} is a {sample.answer_type} question, but this loader was built without "
                               f"an arm frame ({SHOWN_GRID_ENV} / {COORD_FORMAT_ENV}); build one loader per arm")

    def score_points(self, sample: BEARSample, points: Sequence[Point], threshold: int = MASK_THRESHOLD_OFFICIAL,
                     coord_format: Optional[str] = None) -> List[bool]:
        """Official hit test for parsed points written in this loader's arm conventions (``coord_format``: another integer
        convention for the integer pairs, on the same shown image)."""
        self._require_arm(sample)
        mask = self._mask(sample)
        width, height = sample.size
        fmt = coord_format or self.coord_format
        return [point_hit(mask, *point_to_original(x, y, fmt, width, height, self.shown_grid), threshold=threshold) for x, y in points]

    def score_boxes(self, sample: BEARSample, boxes: Sequence[Sequence[float]], threshold: int = MASK_THRESHOLD_OFFICIAL,
                    coord_format: Optional[str] = None) -> List[float]:
        """Official IoU for parsed boxes written in this loader's arm conventions (``coord_format`` as in ``score_points``)."""
        self._require_arm(sample)
        mask = self._mask(sample)
        width, height = sample.size
        fmt = coord_format or self.coord_format
        return [box_iou(mask, quad_to_original(q, fmt, width, height, self.shown_grid), threshold=threshold) for q in boxes]

    def exceeds_shown(self, sample: BEARSample, pairs: Sequence[Point]) -> bool:
        """True when an integer pair holds a value above the width (x) or the height (y) of the image this loader's arm was
        shown: such a value cannot be a pixel of that image."""
        self._require_arm(sample)
        _x0, _y0, _cw, _ch, shown_w, shown_h = shown_frame(sample.size[0], sample.size[1], grid=self.shown_grid)
        return any(x > shown_w or y > shown_h for x, y in pairs)

    def extract_answer(self, prediction: str) -> str:
        """The predicted option letter or "" (letter questions; the option-text rule needs the sample)."""
        return extract_letter(prediction)[0]

    def score_item(self, sample: BEARSample, prediction: str) -> Dict[str, Any]:
        prediction = "" if prediction is None else str(prediction)
        if sample.answer_type == "letter":
            read = read_letter(prediction, list(sample.choices))
            letter, rule = read["letter"], read["rule"]
            out_of_range = bool(letter) and letter not in _LETTERS[:sample.n_options]
            ok = bool(letter) and not out_of_range and letter == str(sample.answer)
            disagree = bool(read["answers_disagree"])
            return {"score": 1.0 if ok else 0.0, "correct": ok, "unparsed": not letter, "parsed": letter,
                    "parse_rule": f"{rule}:out_of_range" if out_of_range else rule, "out_of_range": out_of_range,
                    "n_answer_texts": read["n_answer_texts"], "answers_disagree": disagree,
                    "letters_named": int(read["letters_named"]),
                    "disagreeing_answers": disagree or read["letters_named"] > 1}
        other_fmt = OTHER_INTEGER_FORMAT.get(str(self.coord_format))
        if sample.answer_type == "point":
            read = read_points(prediction)
            points = list(read["points"])
            hits = self.score_points(sample, points)
            hits127 = self.score_points(sample, points, MASK_THRESHOLD_SENSITIVITY)
            hits_other = self.score_points(sample, points, coord_format=other_fmt)
            ok = bool(hits) and all(hits)
            normalized = [is_normalized(x, y) for x, y in points]
            disagree = bool(read["answers_disagree"])
            return {"score": 1.0 if ok else 0.0, "correct": ok, "unparsed": not points,
                    "parsed": [[float(x), float(y)] for x, y in points[:16]], "parse_rule": read["rule"], "out_of_range": False,
                    "n_points": len(points), "n_points_in_mask": int(sum(hits)),
                    "score_first_point": 1.0 if hits[:1] == [True] else 0.0, "score_last_point": 1.0 if hits[-1:] == [True] else 0.0,
                    "score_gt127": 1.0 if (hits127 and all(hits127)) else 0.0,
                    "n_answer_texts": read["n_answer_texts"], "answers_disagree": disagree, "disagreeing_answers": disagree,
                    "score_other_integer": 1.0 if (hits_other and all(hits_other)) else 0.0,
                    "integer_exceeds_shown": self.exceeds_shown(sample, [p for p, f in zip(points, normalized) if not f]),
                    "point_convention": _convention(normalized)}
        read = read_boxes(prediction)
        boxes = list(read["boxes"])
        ious = self.score_boxes(sample, boxes)
        ious127 = self.score_boxes(sample, boxes, MASK_THRESHOLD_SENSITIVITY)
        ious_other = self.score_boxes(sample, boxes, coord_format=other_fmt)
        score = min(ious) if ious else 0.0
        normalized = [quad_is_normalized(q) for q in boxes]
        corners = [c for q, f in zip(boxes, normalized) if not f for c in ((q[0], q[1]), (q[2], q[3]))]
        disagree = bool(read["answers_disagree"])
        return {"score": float(score), "correct": None, "unparsed": not boxes,
                "parsed": [[float(v) for v in q] for q in boxes[:16]], "parse_rule": read["rule"], "out_of_range": False,
                "n_boxes": len(boxes), "iou_first": float(ious[0]) if ious else 0.0, "iou_last": float(ious[-1]) if ious else 0.0,
                "score_gt127": float(min(ious127)) if ious127 else 0.0,
                "n_answer_texts": read["n_answer_texts"], "answers_disagree": disagree, "disagreeing_answers": disagree,
                "score_other_integer": float(min(ious_other)) if ious_other else 0.0,
                "integer_exceeds_shown": self.exceeds_shown(sample, corners),
                "point_convention": _convention(normalized)}

    def evaluate_single(self, sample: BaseBenchmarkSample, prediction: str) -> Optional[float]:
        return self.score_item(sample, prediction)["score"]

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        """Scores over self.data: item mean, category mean, strata tables, priors and one detailed row per item."""
        self.refresh_recording_clusters()                  # the frame caches may have been written after the loader was built
        detailed: List[Dict[str, Any]] = []
        missing = 0
        for s in self.data:
            raw = get_prediction(predictions, s.sample_id, default=None)
            if raw is None:
                missing += 1
            text = "" if raw is None else str(raw)
            r = self.score_item(s, text)
            row: Dict[str, Any] = {
                "sample_id": s.sample_id, "category": s.category, "skill": s.skill, "category_skill": f"{s.category}/{s.skill}",
                "answer_type": s.answer_type, "media_type": s.media_type, "lowres": bool(s.lowres), "short_edge": s.short_edge,
                "image_size": s.image_size, "video_size": s.video_size, "cluster": s.cluster,
                "cluster_recording": s.cluster_recording or s.cluster, "episode_id": s.episode_id,
                "official_category": s.official_category, "n_options": s.n_options, "gold": str(s.answer), "gold_text": s.gold_text,
                "missing": raw is None, "scorer_arm": None, "shown_grid": None, "coord_format": None, "chance_p": None,
            }
            if s.answer_type == "letter":
                texts = [_norm_text(c) for c in s.choices]
                lengths = [len(c) for c in s.choices]
                row.update({"chance_p": 1.0 / s.n_options, "longest_option_hit": lengths.index(max(lengths)) == s.answer_index,
                            "shortest_option_hit": lengths.index(min(lengths)) == s.answer_index, "gold_text_norm": texts[s.answer_index]})
            else:
                facts = self.mask_facts(s)
                full_both = all(facts[f"visible_{g}"] >= 1.0 for g in SHOWN_GRIDS)
                row.update({"scorer_arm": self.scorer_arm, "shown_grid": self.shown_grid, "coord_format": self.coord_format,
                            "mask_area_frac": round(facts["area_frac"], 6), "mask_area_frac_gt127": round(facts["area_frac_gt127"], 6),
                            **{f"mask_visible_{g}": round(facts[f"visible_{g}"], 6) for g in SHOWN_GRIDS},
                            "target_view": TARGET_VIEWS[0] if full_both else TARGET_VIEWS[1]})
                if s.answer_type == "point":
                    row.update({"chance_p": facts[f"chance_{self.shown_grid}"],
                                "centre_hit": bool(self.score_points(s, [(0.5, 0.5)])[0])})
                else:
                    row.update({"full_image_iou": self.score_boxes(s, [(0.0, 0.0, 1.0, 1.0)])[0],
                                "centre_box_iou": self.score_boxes(s, [(0.25, 0.25, 0.75, 0.75)])[0]})
            row.update(r)
            row["prediction"] = text
            detailed.append(row)

        def mean(values) -> float:
            values = list(values)
            return float(math.fsum(values) / len(values)) if values else 0.0

        def stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            return {"score": mean(d["score"] for d in rows), "accuracy": mean(d["score"] for d in rows), "n": len(rows),
                    "total": len(rows), "score_sum": float(math.fsum(d["score"] for d in rows)),
                    "unparsed": sum(1 for d in rows if d["unparsed"]), "missing": sum(1 for d in rows if d["missing"]),
                    "lowres": sum(1 for d in rows if d["lowres"]),
                    "chance": mean(d["chance_p"] for d in rows if d["chance_p"] is not None) if any(d["chance_p"] is not None for d in rows) else None}

        def table(key: str, order: Sequence[Any]) -> Dict[str, Dict[str, Any]]:
            groups: Dict[Any, List[Dict[str, Any]]] = {}
            for d in detailed:
                groups.setdefault(d[key], []).append(d)
            keys = [k for k in order if k in groups] + sorted((k for k in groups if k not in order), key=str)
            return {str(k): stats(groups[k]) for k in keys}

        def letter_prior(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            rows = [d for d in rows if d["answer_type"] == "letter"]
            if not rows:
                return {}
            gc: Dict[str, int] = {}
            tc: Dict[str, int] = {}
            for d in rows:
                gc[d["gold"]] = gc.get(d["gold"], 0) + 1
                tc[d["gold_text_norm"]] = tc.get(d["gold_text_norm"], 0) + 1
            best = max(gc, key=lambda k: (gc[k], -_LETTERS.index(k)))
            best_text = min(tc, key=lambda k: (-tc[k], k))
            return {"n": len(rows), "chance": mean(d["chance_p"] for d in rows), "gold_letter_counts": {k: gc[k] for k in sorted(gc)},
                    "majority_letter": best, "majority_letter_accuracy": gc[best] / len(rows),
                    "majority_gold_text": best_text, "majority_gold_text_accuracy": tc[best_text] / len(rows),
                    "distinct_gold_texts": len(tc),
                    "longest_option_accuracy": mean(1.0 if d["longest_option_hit"] else 0.0 for d in rows),
                    "shortest_option_accuracy": mean(1.0 if d["shortest_option_hit"] else 0.0 for d in rows)}

        per_category = table("category", CATEGORIES)
        letters = [d for d in detailed if d["answer_type"] == "letter"]
        points = [d for d in detailed if d["answer_type"] == "point"]
        boxes = [d for d in detailed if d["answer_type"] == "box"]
        for c, st in per_category.items():
            rows = [d for d in detailed if d["category"] == c]
            st["metric"] = "mean_iou" if c == "bbox" else "accuracy"
            st["letter_prior"] = letter_prior(rows)
        episodes: Dict[str, List[float]] = {}
        for d in detailed:
            if d["category"] == LONG_HORIZON:
                episodes.setdefault(d["episode_id"], []).append(d["score"])
        full_episodes = sum(1 for v in episodes.values() if all(x == 1.0 for x in v))
        all_questions: Dict[str, int] = {}
        for r in self.records:
            if r["category"] == LONG_HORIZON:
                all_questions[r["episode_id"]] = all_questions.get(r["episode_id"], 0) + 1
        clusters: Dict[str, int] = {}
        for d in detailed:
            clusters[d["cluster"]] = clusters.get(d["cluster"], 0) + 1
        cluster_hist: Dict[str, int] = {}
        for n in clusters.values():
            cluster_hist[str(n)] = cluster_hist.get(str(n), 0) + 1
        recordings: Dict[str, int] = {}
        for d in detailed:
            recordings[d["cluster_recording"]] = recordings.get(d["cluster_recording"], 0) + 1
        recording_hist: Dict[str, int] = {}
        for n in recordings.values():
            recording_hist[str(n)] = recording_hist.get(str(n), 0) + 1
        rules: Dict[str, int] = {}
        for d in detailed:
            rules[d["parse_rule"]] = rules.get(d["parse_rule"], 0) + 1
        total = len(detailed)
        flagged = [d for d in detailed if d["disagreeing_answers"]]
        kept = [d for d in detailed if not d["disagreeing_answers"]]

        def other_where_exceeding(rows: List[Dict[str, Any]]) -> float:
            return mean(d["score_other_integer"] if d.get("integer_exceeds_shown") else d["score"] for d in rows)
        results: Dict[str, Any] = {
            "benchmark": "BEAR",
            "scorer_arm": self.scorer_arm, "shown_grid": self.shown_grid, "coord_format": self.coord_format,
            "annotation_sha256": dict(self.annotation_sha256),
            "total_samples": total,
            "correct_samples": int(sum(1 for d in detailed if d["score"] == 1.0)),
            "overall_accuracy": mean(d["score"] for d in detailed),
            "category_mean_score": mean(st["score"] for st in per_category.values()),
            "overall_aggregation": "overall_accuracy = mean item score (1 / 0 on letter and point questions, the IoU on box "
                                   "questions); category_mean_score = unweighted mean of the category scores; the official "
                                   "scorer reports each annotation file on its own: accuracy, or the mean IoU for bbox",
            "n_items": total,
            "letter_accuracy": mean(d["score"] for d in letters), "letter_n": len(letters),
            "pointing_accuracy": mean(d["score"] for d in points), "pointing_n": len(points),
            "bbox_mean_iou": mean(d["score"] for d in boxes), "bbox_n": len(boxes),
            "missing_predictions": missing,                                    # ids absent from the prediction dict (scored 0, also unparsed)
            "unparsed_predictions": sum(1 for d in detailed if d["unparsed"]),   # no answer could be read (incl. empty / missing)
            "degenerate_predictions": rules.get(DEGENERATE_RULE, 0),           # unparsed because beyond a reading bound
            "out_of_range_predictions": sum(1 for d in detailed if d["out_of_range"]),   # a letter beyond the question's options: wrong
            "answers_disagree_predictions": sum(1 for d in detailed if d["answers_disagree"]),   # answer texts that do not agree
            "multi_letter_predictions": sum(1 for d in letters if d["letters_named"] > 1),      # a scored answer text naming several options
            "disagreeing_answers_predictions": len(flagged),                                    # either of the two: the sensitivity's flag
            "disagreeing_answers_per_answer_type": {a: sum(1 for d in flagged if d["answer_type"] == a) for a in ANSWER_TYPES},
            "multi_point_predictions": sum(1 for d in points if d["n_points"] > 1),
            "multi_box_predictions": sum(1 for d in boxes if d["n_boxes"] > 1),
            "integer_predictions": sum(1 for d in points + boxes if d["point_convention"] in ("integer", "mixed")),
            "integer_exceeds_shown_predictions": sum(1 for d in points + boxes if d["integer_exceeds_shown"]),
            "integer_exceeds_shown_per_answer_type": {"point": sum(1 for d in points if d["integer_exceeds_shown"]),
                                                      "box": sum(1 for d in boxes if d["integer_exceeds_shown"])},
            "parse_rule_counts": {k: rules[k] for k in sorted(rules)},
            "chance_accuracy": mean(d["chance_p"] for d in detailed if d["chance_p"] is not None),   # letter and point questions
            "letter_prior": letter_prior(detailed),
            "majority_letter_per_category_accuracy": (mean(
                1.0 if d["gold"] == per_category[d["category"]]["letter_prior"]["majority_letter"] else 0.0 for d in letters)
                if letters else 0.0),
            "pointing_prior": {"n": len(points), "random_point": mean(d["chance_p"] for d in points),
                               "centre_point": mean(1.0 if d["centre_hit"] else 0.0 for d in points)} if points else {},
            "bbox_prior": {"n": len(boxes), "full_image_box_mean_iou": mean(d["full_image_iou"] for d in boxes),
                           "centre_box_mean_iou": mean(d["centre_box_iou"] for d in boxes)} if boxes else {},
            "sensitivity": {
                "pointing_first_point_accuracy": mean(d["score_first_point"] for d in points),
                "pointing_last_point_accuracy": mean(d["score_last_point"] for d in points),
                "pointing_gt127_accuracy": mean(d["score_gt127"] for d in points),
                "bbox_first_box_mean_iou": mean(d["iou_first"] for d in boxes),
                "bbox_last_box_mean_iou": mean(d["iou_last"] for d in boxes),
                "bbox_gt127_mean_iou": mean(d["score_gt127"] for d in boxes),
                # every integer pair read on the other declared convention (rows without one keep their score)
                "pointing_other_integer_accuracy": mean(d["score_other_integer"] for d in points),
                "bbox_other_integer_mean_iou": mean(d["score_other_integer"] for d in boxes),
                # Agent arm only: rows whose integers cannot be pixels of the shown image take the other reading (the 0-1000
                # grid). None in the no-tool arm's summary, where an integer above the shown size is the declared convention.
                "exceeding_integers_on_other_convention": ({
                    "rows": sum(1 for d in points + boxes if d["integer_exceeds_shown"]),
                    "overall_accuracy": other_where_exceeding(detailed), "pointing_accuracy": other_where_exceeding(points),
                    "bbox_mean_iou": other_where_exceeding(boxes)} if self.scorer_arm == "agent" else None),
                # This arm's scores without its own flagged rows (descriptive; the paired sensitivity drops a question when
                # either arm's row is flagged and is computed from the rows of both arms).
                "without_disagreeing_answers": {
                    "n": len(kept), "dropped": len(flagged), "overall_accuracy": mean(d["score"] for d in kept),
                    "letter_accuracy": mean(d["score"] for d in kept if d["answer_type"] == "letter"),
                    "pointing_accuracy": mean(d["score"] for d in kept if d["answer_type"] == "point"),
                    "bbox_mean_iou": mean(d["score"] for d in kept if d["answer_type"] == "box")},
            },
            "per_category": per_category,
            "per_category_n": {c: st["n"] for c, st in per_category.items()},
            "per_category_chance": {c: st["chance"] for c, st in per_category.items()},
            "per_category_skill": table("category_skill", []),
            "per_answer_type": table("answer_type", ANSWER_TYPES),
            "per_media_type": table("media_type", MEDIA_TYPES),
            "per_lowres": table("lowres", [False, True]),
            "per_target_view": {k: stats([d for d in points + boxes if d["target_view"] == k]) for k in TARGET_VIEWS
                                if any(d["target_view"] == k for d in points + boxes)},
            "lowres_items": sum(1 for d in detailed if d["lowres"]),
            "long_horizon_episode_strict": {
                "episodes": len(episodes), "fully_correct_episodes": full_episodes,
                "episode_level_acc": (full_episodes / len(episodes)) if episodes else 0.0,
                "episodes_with_all_questions_loaded": sum(1 for e, v in episodes.items() if len(v) == all_questions.get(e)),
                "note": "an episode counts when every LOADED question of it is right; the official figure needs all 239 questions",
            },
            "cluster_key": "cluster",
            "n_clusters": len(clusters),
            "cluster_size_histogram": {k: cluster_hist[k] for k in sorted(cluster_hist, key=int)},
            "cluster_key_2": "cluster_recording",              # coarser: clusters joined over clips that share their first cached frame
            "n_clusters_recording": len(recordings),
            "cluster_recording_size_histogram": {k: recording_hist[k] for k in sorted(recording_hist, key=int)},
            "recording_clips_without_cache": self.recording_clips_without_cache,
            "detailed_results": detailed,
        }
        if output_dir:
            write_results_summary(output_dir, results)
            write_json(os.path.join(output_dir, "results_details.json"), detailed)
        self.pretty_print_results(results)
        return results

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        arm = (f"{str(results.get('scorer_arm')).replace('_', '-')} arm: shown grid {results.get('shown_grid')}, integer convention "
               f"{results.get('coord_format')}") if results.get("scorer_arm") else "no arm frame"
        print(f"\n{'=' * 96}")
        print(f"BEAR Results  ({arm})")
        print(f"{'=' * 96}")
        print(f"Items: {results['total_samples']}  mean score {results['overall_accuracy'] * 100:.2f}%  (mean of categories "
              f"{results['category_mean_score'] * 100:.2f}%; letters {results['letter_accuracy'] * 100:.2f}% of {results['letter_n']}, "
              f"pointing {results['pointing_accuracy'] * 100:.2f}% of {results['pointing_n']}, bbox mean IoU "
              f"{results['bbox_mean_iou'] * 100:.2f}% of {results['bbox_n']})")
        print(f"  unparsed {results['unparsed_predictions']}, out-of-range {results['out_of_range_predictions']}, missing "
              f"{results['missing_predictions']}, disagreeing answer texts {results['answers_disagree_predictions']}, answers naming "
              f"several letters {results['multi_letter_predictions']}, several points {results['multi_point_predictions']}, several "
              f"boxes {results['multi_box_predictions']}, integer answers {results['integer_predictions']} "
              f"({results['integer_exceeds_shown_predictions']} above the shown size)")
        lp, pp, bp = results.get("letter_prior") or {}, results.get("pointing_prior") or {}, results.get("bbox_prior") or {}
        if lp:
            print(f"  letter priors: chance {lp['chance'] * 100:.1f}%, majority letter per category "
                  f"{results['majority_letter_per_category_accuracy'] * 100:.1f}%, longest option {lp['longest_option_accuracy'] * 100:.1f}%, "
                  f"shortest option {lp['shortest_option_accuracy'] * 100:.1f}%")
        if pp:
            print(f"  pointing priors: one random point {pp['random_point'] * 100:.1f}%, centre point {pp['centre_point'] * 100:.1f}%")
        if bp:
            print(f"  bbox priors: full-image box {bp['full_image_box_mean_iou'] * 100:.1f}%, centre box {bp['centre_box_mean_iou'] * 100:.1f}% (mean IoU)")
        ep = results.get("long_horizon_episode_strict") or {}
        if ep.get("episodes"):
            print(f"  long-horizon episodes fully right: {ep['fully_correct_episodes']} / {ep['episodes']} (of the loaded questions; "
                  f"{ep['episodes_with_all_questions_loaded']} episodes complete)")
        for title, key in (("Category", "per_category"), ("Category / skill", "per_category_skill"), ("Answer type", "per_answer_type"),
                           ("Media", "per_media_type"), ("Low resolution", "per_lowres"), ("Target view", "per_target_view")):
            tab = results.get(key, {})
            if not tab:
                continue
            print(f"\n{title:<42s} {'Score':>8s} {'Chance':>7s} {'N':>6s} {'Unparsed':>9s}")
            print(f"{'-' * 42} {'-' * 8} {'-' * 7} {'-' * 6} {'-' * 9}")
            for name, st in tab.items():
                chance = f"{st['chance'] * 100:>6.1f}%" if st.get("chance") is not None else f"{'-':>7s}"
                print(f"{name:<42s} {st['score'] * 100:>7.2f}% {chance} {st['n']:>6d} {st['unparsed']:>9d}")
        print(f"{'=' * 96}\n")


def _convention(flags: Sequence[bool]) -> str:
    """How the scored points / boxes of a reply were written: normalized, integer, mixed or none."""
    if not flags:
        return "none"
    return "normalized" if all(flags) else ("integer" if not any(flags) else "mixed")
