"""EgoProx (Li et al., CVPR 2026; arXiv 2605.24456) -- data loader, frame policy and letter-accuracy scorer.

EgoProx evaluates egocentric 3D proximity reasoning from first-person video frames recorded with Aria glasses (Aria Digital
Twin and Ego-Exo4D). The release holds 2,405 items, each with eight frames of one clip in temporal order:

    group (the file's ``source``)    n   ADT  Ego-Exo4D  what is asked
    Intention_Approx               386   191        195  next gaze target with its distance / head turn in degrees
    Intention_Relative             342   193        149  next gaze region / head direction
    Exploration_Approx             187   187          -  navigation plan with distances
    Exploration_Relative           191   191          -  navigation plan with directions
    Exploitation_Approx            422   128        294  next hand interaction or placement with a distance
    Exploitation_Relative          693   126        567  next interaction (grasp side, placement, movement)
    multiple choice, five options 2,221 1,016      1,205  <- loaded
    Chain of Actions               184     -        184  ordered keysteps + direction letters, a structured answer <- NOT loaded

The six multiple-choice groups are the six accuracy columns of the paper's leaderboard (Intention / Exploration / Exploitation
x Approx. / Relative); the paper reports one accuracy per column and no overall number. Chain of Actions needs a structured
output and its own three metrics (Act-Acc, Rel-Acc-S, Rel-Acc-L); it is excluded at load and only counted
(``chain_item_ids``, ``excluded_chain_of_actions_items``).

Data layout (``data/EgoProx/``, the layout of the official repository's ``data/`` folder):
    egoprox_test.json        the official question file (https://github.com/lijinzhao30/Egoprox, data/egoprox_test.json; sha256
                             3cd05c55...a2d1 at commit dd90184). One row per item: id (1..2405), source (the group), data (a
                             system turn and a user turn: eight {"type": "image", "image": "Frames/<id>/00k.png"} entries, then
                             one text with the question, the lines "A. .." to "E. .." and the official answer-format tail),
                             correct_option (letter; Chain of Actions rows carry correct_answer instead). A file with
                             another sha256 raises at load unless ``allow_unpinned=True`` is passed: the source rule, the
                             clip clusters and the expected counts describe the pinned release only.
    Frames/<id>/001.png .. 008.png   unpacked from Frames.tar (HF lijinzhao30/EgoProx, CC BY-NC 4.0; sha256 b15d543a...c327);
                             640 x 640 PNG for every multiple-choice item (616 x 616 for Chain of Actions): RGB for ids
                             1-1016 and 2222-2405, RGBA with an opaque alpha channel for ids 1017-2221. Four items
                             repeat a frame file inside their own list (ids 1641, 1673, 1795 and 1863 hold 3, 2, 3 and 6
                             distinct files); both arms receive the eight listed files as they are.
The release names neither the source dataset nor the clip of an item. Both are derived here and pinned to the release:
    source        "adt" for ids 1-1016, "egoexo4d" for ids 1017-2405. Inferred, not a released field: it reproduces the
                  published counts (1,016 / 1,389) and the denominators of the paper's cross-dataset table (ADT: Intention
                  384, Exploration 378, Exploitation 254; Ego-Exo4D: Intention 344, Exploitation 861), coincides with the
                  PNG encoding (RGB / RGBA) and with the wording of the items, and no frame is shared across the boundary.
    clip_cluster  "clip_<smallest item id>" of the item's frame-sharing component: two items are linked when they hold a
                  byte-identical frame file (sha256), and components are closed under that link. 1,545 clusters over the
                  2,221 items (1,071 single items; the largest cluster has 10 items). 802 item pairs hold the identical
                  eight frames: 602 pair the Approx and the Relative item of one task, 200 are two items of one group.
                  Such a pair is dependent through its shared frames, not through a shared question or answer: the
                  question lines are equal in 36 of the 802 pairs, the gold option texts in 14, and the gold letters
                  coincide in 157 (19.6 %, the chance rate of five options). The components are stored in
                  ``_CLIP_CLUSTER_TABLE`` (``frame_sharing_components`` and ``cluster_table_of`` re-derive it from the
                  sha256 of the frame files). A lower bound on dependence: clips cut from the same recording without a
                  common frame stay separate.

Sample: sample_id = "egoprox_<id, four digits>"; question = the first paragraph of the official system prompt verbatim (who
"the person" is, the egocentric direction frame), a blank line, then the official question line verbatim; ``choices`` = the
five official option texts keyed A-E (both entrypoints append them as "A. text" lines, so the question never lists them);
answer = the gold letter; question_type = group. Dropped from the official messages, because they only fix the official
output format: the system prompt's "Output format: ... The correct answer is <B>" block and the user turn's tail ("Think step
by step. Choose the most appropriate option. The option letter in your answer should be enclosed in angle brackets (<>).
Finally, end your answer with: The correct answer is <>"). Every row is checked against exactly this structure and the loader
raises on a row that deviates. ``data_specific_prompt`` = "Answer with the option's letter from the given choices directly."
Extra fields: item_id, group, task, proximity, source, clip_cluster, gold_text, n_frames, n_options, frame_files,
official_question, and the lazily read frame_sizes / native_size / short_edge / lowres (native short edge below 480 px; False
for every released item).

Frames: the item's listed frames in the listed (temporal) order at native size -- at most 32, inclusive-uniform positions
round(i * (n - 1) / 31) when an item lists more; every released item lists eight, so both arms receive all eight. No fps or
video attributes are set (the release has none), so the agent harness treats the item as an ordered multi-image input. A
missing frame file raises at load (``require_media``), because the no-tool entrypoint silently skips missing paths.

Scoring (``evaluate_single`` / ``evaluate``): letter accuracy, as the official ``evaluate.py`` (answer == correct_option per
group, an unparsed answer is wrong). Declared deviation: the official parse -- the last "The correct answer is <X>" of the
reply -- belongs to the output format that is not requested here; the harness's letter extraction is used instead: the
section of mvrobobench.py (options A-E), a verbatim copy except for one statement in ``_final_snippet`` (keep the rest in
sync). TeX wrappers are removed, then the text is read in this order: the LAST ``\\boxed{}`` -> answer markers -> a bare /
leading delimited letter -> weak markers -> "(X)" / "X." / final-token letter -> an exact, case-insensitive match of the reply
(its final line, the boxed content or the text after the last answer marker) to one option text. The last box is the last
complete one, or a trailing unterminated "\\boxed{X" fragment when it is the only box or when the text before it holds the
stray "}" that the no-tool entrypoint's greedy strip leaves (the fragment is then the reply's real last box). A trailing
fragment after a complete box of a raw reply -- a reply cut inside a later box -- is dropped, because the strip of the same
reply never sees it. Undecided answers ("A or B"), letters outside A-E and any other text are unparsed and score 0. Metrics:
overall_accuracy (item micro; the statistic of a paired comparison between two arms), overall_macro6 (unweighted mean of the
six leaderboard columns), per_group, per_task, per_proximity, per_source, per_group_source, per_lowres, missing / unparsed
counts, chance (1 / 5), gold-letter priors overall and per group, parsed_rule_counts, na_replies / na_replies_credited, the
question file's annotation_sha256 / annotation_pinned / snapshot_complete, and detailed_results: one row per item with its
strata (group, task, proximity, source), ``clip_cluster``, ``parsed_rule`` (the rule that produced the letter) and
``reply_is_na`` (the text read for the answer is just "N/A", which the extraction reads as option A). Nothing here depends on
which arm produced the text; one reply can still be read differently raw and after the no-tool entrypoint's strip in the
cases listed in the docstring of ``_final_snippet`` (a reply cut inside a box, unbalanced braces, a first box that encloses
another box plus a TeX wrapper or other text).

Reference: https://github.com/lijinzhao30/Egoprox ; https://lijinzhao30.github.io/Egoprox/ ; HF lijinzhao30/EgoProx.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from spatial_agent.evals.base import BaseBenchmark, BaseBenchmarkSample
from spatial_agent.evals.scoring import get_prediction, write_json, write_results_summary

ANNOTATION_FILE = "egoprox_test.json"
ANNOTATION_SHA256 = "3cd05c55b0bada0da220cbca1e1bdfae772df225c438555ea1162c2f6628a2d1"   # official repo, commit dd90184
FRAMES_DIR = "Frames"
MAX_FRAMES = 32                       # frames returned per item (every released item lists eight)
LOWRES_SHORT_EDGE = 480               # lowres = native short edge below this many pixels
MEDIA_WORKERS = 8                     # threads for the existence check and the header reads

TASKS = ["Intention", "Exploration", "Exploitation"]
PROXIMITIES = ["Approx", "Relative"]
GROUPS = [f"{t}_{p}" for t in TASKS for p in PROXIMITIES]          # the file's ``source`` values = the leaderboard columns
CHAIN_GROUP = "Chain of Actions"                                    # structured-output items: excluded at load
SOURCES = ["adt", "egoexo4d"]
ADT_MAX_ID = 1016                     # ids 1..1016 are Aria Digital Twin, 1017..2405 Ego-Exo4D (inferred; see the docstring)
# Items per (group, source) in the pinned release: the expected item counts and the loader's completeness check.
EXPECTED_COUNTS: Dict[Tuple[str, str], int] = OrderedDict([
    (("Intention_Approx", "adt"), 191), (("Intention_Approx", "egoexo4d"), 195),
    (("Intention_Relative", "adt"), 193), (("Intention_Relative", "egoexo4d"), 149),
    (("Exploration_Approx", "adt"), 187), (("Exploration_Relative", "adt"), 191),
    (("Exploitation_Approx", "adt"), 128), (("Exploitation_Approx", "egoexo4d"), 294),
    (("Exploitation_Relative", "adt"), 126), (("Exploitation_Relative", "egoexo4d"), 567),
])
EXPECTED_N = sum(EXPECTED_COUNTS.values())      # 2,221 multiple-choice items
EXPECTED_CHAIN = 184                            # Chain of Actions items (excluded)
EXPECTED_ROWS = EXPECTED_N + EXPECTED_CHAIN     # 2,405
ID_PREFIX = "egoprox_"
CLUSTER_PREFIX = "clip_"
CLUSTER_KEY = "clip_cluster"                    # the detailed_results field for cluster-level statistics

# First paragraph of the official system prompt of every multiple-choice item, verbatim: the input description and the
# definitions every question relies on ("the person" is the camera wearer; directions are egocentric).
QUESTION_PREAMBLE = (
    "You are an expert in spatial reasoning, path planning, and human intention and behavior prediction.\n"
    "You will be given a sequence of continuous first-person video frames, a question, and multiple-choice options.\n"
    "The video is captured from the camera wearer’s own first-person (egocentric) viewpoint — that is, “the person” or "
    "“the human” mentioned in the question refers to the camera wearer.\n"
    "All spatial directions (front, back, left, right, and their diagonals) are defined in this egocentric frame.\n"
    "Your task is to analyze the visual content from this first-person perspective, reason about the scene in relation to "
    "the question, and select the correct answer from the provided options."
)
# The two parts of the official messages that only fix the official output format; they are verified on every row and dropped.
OFFICIAL_OUTPUT_FORMAT = ("\n\nOutput format: Your final line must be: The correct answer is <>.\nExample:\n(Reasoning...)\n"
                          "The correct answer is <B>")
OFFICIAL_ANSWER_TAIL = ("\n\n\n\nThink step by step.\nChoose the most appropriate option. The option letter in your answer "
                        "should be enclosed in angle brackets (<>).\n\nFinally, end your answer with: The correct answer is <>")
OFFICIAL_SYSTEM_PROMPT = QUESTION_PREAMBLE + OFFICIAL_OUTPUT_FORMAT
ANSWER_PROMPT = "Answer with the option's letter from the given choices directly."

_FRAME_RE = re.compile(r"Frames/(\d+)/(\d{3})\.png")
_MC_TEXT_RE = re.compile(r"\A([^\n]+)\n" + "".join(L + r"\. ([^\n]+)\n" for L in "ABCD") + r"E\. ([^\n]+)\Z")

# Frame-sharing components with two or more multiple-choice items in the pinned release: item ids joined by ",", components
# by ";" (474 components, 1,150 items; every other item is a cluster of its own). ``cluster_table_of`` applied to
# ``frame_sharing_components`` of the sha256 of the released frame files gives this text again.
_CLIP_CLUSTER_TABLE = (
    "2,123;4,132;6,97;9,121;10,78;12,120;15,86;18,106;20,119;21,99;24,94;25,100;26,83;27,76;30,143;31,80;32,103;33,134;"
    "34,93;35,49,89,110,693;36,91;37,138;38,75;39,141;40,124;43,137;46,127;50,118;51,84;52,90;54,95;56,108;59,139;60,129;"
    "61,96;62,112;64,122;67,77;69,128;70,109;73,130,917,972;145,280,353,359;146,225,454,465;147,216,374,404;"
    "148,185,209,220,401,451,502,511;149,483;150,391,396;151,158,210,420,443,471;152,251,264,473,496;153,430;154,350;"
    "155,486;156,223,409,449;157,252,492;159,477,521;160,442;161,429;162,403;163,266,367,495;164,302,333,344,512;166,331;"
    "167,179,204,393,418,439;168,311;169,415;170,351,543;171,270,348,399;172,175,341,355;173,269,371,440;176,485;"
    "177,254,447,493;178,437;180,416;181,446;182,275,299,373,459,461;183,425;184,470;186,222,290,339,363,375;187,432,519;"
    "188,242,253,379,457;189,195,347,412;190,423;191,273,398,405;192,256,257,366,413,522;193,436;194,395;196,291,318;"
    "197,277,478,488;198,314,321,381,489,517;199,283;201,370;202,490;203,410;205,450;206,383;207,361;211,308,364,467;"
    "212,365,421;213,448;214,388;215,362;217,463;218,337;219,289,307,386,509;221,394;224,288,458,468;226,515;227,506;"
    "228,259,476,487;229,300,400,479;230,279,389,484;231,481;232,332;233,245,387,466;234,316,411,504;235,247,378,472;"
    "236,408,444;237,250,357,503;238,427,460;239,514;240,303,354,433,773,808,817,906,911,966;241,424;243,516;"
    "244,248,441,494;246,352;249,340;255,349;258,313,335,342;260,281,384,426;261,464;262,392,550,604;265,330,480,500;"
    "267,346,407,431;268,376;271,498;272,385;274,507;278,518;282,368,372;285,380;286,453;287,456;292,419;293,343;294,497;"
    "295,491;296,334;297,369;298,510;301,474;304,414;305,445;306,422;309,505;312,513;315,417;317,336;319,455;320,338;"
    "322,501;323,390;325,434;326,482;327,377;328,358;329,435;345,360;356,475;382,499,520;397,402,462;452,469;531,603;"
    "533,540;534,584;539,611;549,557;561,569,612;566,581;573,662;576,583;585,614;593,608;607,670;625,650;632,682,709;"
    "634,673;638,690,718;641,698;657,695;661,716;664,689;666,669;685,704;691,713;702,711;722,822;723,897;724,845;725,819;"
    "726,761,879,896;727,876;728,864;729,891;730,846;731,860;732,844;733,829;734,747,840,898;735,764,872,895;736,815;"
    "737,801,858,882;738,889;739,857;740,884;741,868;742,744,827,843;743,839;745,866;746,903;748,803,850,853;749,834;"
    "750,836;751,835;752,779,856,874;753,877;754,777,816,830;755,847;756,873;757,888;759,768,863,865;760,869;762,820;"
    "763,813;765,859;767,831;769,900;770,854;771,825;774,886;775,870;776,871;778,809,848,851;780,824;781,796,828,902;"
    "782,852;783,842;784,862;785,867;786,880;787,789,881,883;788,814;790,833;791,885;792,818;793,826;794,837;795,838;"
    "797,901;798,849;799,875,893;800,894;802,861;804,887;805,905;806,855;807,832;810,904;811,821;812,892;907,962;908,963;"
    "909,964;910,965;912,967;913,968;914,969;915,970;916,971;918,955,973,1010;919,940,974,995;920,935,975,990;921,976;"
    "922,977;923,978;924,979;925,980;926,981;927,982;928,947,983,1002;929,984;930,985;931,986;932,953,987,1008;933,988;"
    "934,989;936,991;937,992;938,993;939,994;941,996;942,997;943,998;944,999;945,1000;946,1001;948,951,1003,1006;"
    "949,1004;950,1005;952,1007;954,1009;956,1011;957,1012;958,1013;959,1014;960,1015;961,1016;1020,1091,1914,2085;"
    "1021,1100;1027,1195;1033,1283;1034,1209;1035,1132;1038,1115;1045,1089;1050,1154;1051,1085;1065,1112,1482,1919,1967;"
    "1070,1920,2003;1075,1113,1916;1076,1182;1078,1093;1079,1938,2131;1084,1097;1098,1204;1099,1156;1108,1220;1120,1992;"
    "1129,1146;1139,1152;1147,1215;1161,1180;1163,1173;1166,1177;1168,1208;1184,1804;1227,1231;1244,1256;1250,2088,2125;"
    "1252,1271;1297,1645,1727,1940,2150;1299,1726;1302,2080,2213;1303,1693,1837;1304,1704;1312,1674;1315,1786;1317,1764;"
    "1318,1843;1325,1751,2176;1327,1787;1333,1680;1334,2101;1335,1619;1339,1852;1342,1654;1343,1549;1346,2070;1347,1768;"
    "1350,1582,2065;1353,1794;1355,1644;1356,1850,1863;1359,1697;1367,1721;1373,1613;1375,1728;1377,1761;1378,1675;"
    "1390,1687;1393,1694;1394,1847;1395,1824;1400,1844,2091,2158,2168;1409,1838;1413,1679;1416,1586;1419,1738;"
    "1426,1692,1856,2064,2113;1427,1596;1430,1975;1433,1698;1434,1707;1435,1683;1436,1805;1437,2015;1440,1678;1446,1585;"
    "1447,1877;1449,1816;1451,1846;1453,1774;1454,1589,2155;1455,1625;1456,1827;1463,1988;1465,1812;1466,1706;1469,1709;"
    "1470,1607;1471,1606;1474,1584;1483,1592;1488,1756,2030;1491,1793;1493,1653,1720;1494,1532,1629,1700;1509,1623;"
    "1511,1666;1512,1821;1515,1632;1516,1862;1517,2049;1518,1601;1521,1718,1859;1535,1750,2036;1537,1792;1541,1796;"
    "1545,1755;1546,1599;1555,1630;1568,1966;1574,1790;1575,1615,1701,1969;1577,1770,1971;1579,1771;1580,1732;1620,1858;"
    "1641,1649;1643,1833,1970,2076;1650,1780;1664,1871;1677,1798,1987,2005,2104;1708,1973;1711,2007;1717,1972;1769,2075;"
    "1784,2059,2182;1808,2027;1831,2079,2093,2215;1945,2141;1948,2160;1952,2202;1953,2159;1958,2181;1959,2174;1962,2169;"
    "1983,2200;1994,2212;1996,2137;1997,2178;1998,2166;2001,2172;2006,2136;2018,2221;2021,2207;2022,2149;2024,2216;"
    "2035,2145;2037,2162;2044,2161;2058,2203;2071,2220;2089,2193;2112,2184;2114,2154"
)


def _cluster_roots(table: str) -> Dict[int, int]:
    """item id -> smallest item id of its component, for the items of the table."""
    roots: Dict[int, int] = {}
    for part in table.split(";"):
        ids = sorted(int(x) for x in part.split(","))
        for i in ids:
            if i in roots:
                raise ValueError(f"EgoProx: item {i} appears in two clip clusters of the table")
            roots[i] = ids[0]
    return roots


_CLUSTER_ROOT = _cluster_roots(_CLIP_CLUSTER_TABLE)


def source_of(item_id: int) -> str:
    """Source dataset of an item of the pinned release: "adt" for ids 1..1016, "egoexo4d" above (inferred rule)."""
    return SOURCES[0] if int(item_id) <= ADT_MAX_ID else SOURCES[1]


def clip_cluster_of(item_id: int) -> str:
    """Cluster key of an item: "clip_<smallest item id of its frame-sharing component>" (its own id when it shares no frame)."""
    return f"{CLUSTER_PREFIX}{_CLUSTER_ROOT.get(int(item_id), int(item_id)):04d}"


def sample_id_of(item_id: int) -> str:
    return f"{ID_PREFIX}{int(item_id):04d}"


def frame_sharing_components(frame_hashes: Mapping[int, Sequence[str]]) -> List[List[int]]:
    """Connected components of the items under "hold a frame with the same hash" -> sorted id lists, ordered by their
    smallest id. ``frame_hashes`` maps an item id to the hashes of its frames."""
    parent: Dict[int, int] = {int(i): int(i) for i in frame_hashes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: Dict[str, int] = {}
    for i in sorted(parent):
        for h in frame_hashes[i]:
            j = owner.setdefault(h, i)
            if j != i:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    comps: Dict[int, List[int]] = {}
    for i in sorted(parent):
        comps.setdefault(find(i), []).append(i)
    return [comps[k] for k in sorted(comps)]


def cluster_table_of(components: Iterable[Sequence[int]]) -> str:
    """The ``_CLIP_CLUSTER_TABLE`` text of a component list (components with two or more items only)."""
    multi = sorted((sorted(int(i) for i in c) for c in components if len(c) > 1), key=lambda c: c[0])
    return ";".join(",".join(str(i) for i in c) for c in multi)


# ── letter extraction: the section of spatial_agent/evals/mvrobobench.py (options A-E) ───────────────────────────────────
# A verbatim copy from ``_LETTERS`` to the end of ``resolve_choice`` except for the function ``_final_snippet``, which
# carries one more statement (see its docstring). Keep everything else in sync with that module.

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
    "boxed_fragment" (content of a trailing unterminated ``\\boxed{``) or "plain" (no box: the whole text).
    A trailing unterminated ``\\boxed{`` is read when it is the only box of the text, or when the text before it holds a "}"
    that closes nothing. That brace is the mark of the CoT entrypoint's greedy strip (the text from the first "\\boxed{" to
    the last "}" of the reply), which leaves "A} ..., but on reflection \\boxed{C" of a two-box reply: there the fragment is
    the reply's real last box and wins over any earlier complete box. Without such a brace the text is a raw reply that was
    cut inside a later box ("\\boxed{A} then finally \\boxed{B"): the strip of that reply ends at its last "}" and never
    sees the fragment, so the fragment is dropped and the last complete box is the answer on both paths. This statement is
    the only difference from the function of the same name in mvrobobench.py, where a trailing fragment always wins.
    Text without any box that holds a stray unmatched "}" -- the remnant the greedy strip leaves when prose after the box
    holds a brace pair: "\\boxed{B}. Wait, the answer is C {x}" -> "B}. Wait, the answer is C {x" -- is cut at that brace
    (brace-balanced from the start, so "\\text{Square}}. Not Manhattan {x" keeps "Square" whole) and the part before it is
    the box's content (kind "boxed"), so the prose after it is ignored exactly as the agent path ignores prose after its box.
    Punctuation is normalised and TeX wrappers removed first, so "\\text{C}" (CoT path, box already stripped by the
    entrypoint) and "\\boxed{\\text{C}}" (agent path, raw) both yield "C".
    Not covered -- the two paths can still read these texts differently:
    (1) A reply cut inside a box, or with unbalanced braces: a later box cut after one of its inner closing braces
    ("\\boxed{A} then \\boxed{\\text{B}": the strip ends at that inner brace and keeps the fragment), a "}" that closes
    nothing in the prose before a cut later box, an unterminated box that encloses a complete one ("\\boxed{A \\boxed{B}")
    and a single box cut inside the TeX wrapper of an option text ("\\boxed{\\text{<option text>}").
    (2) A complete, brace-balanced reply whose answer box encloses another box together with a TeX wrapper or other text,
    when that answer box is the first box of the reply: "\\boxed{\\text{\\boxed{D}}}", "\\boxed{Answer: \\boxed{D}}",
    "\\boxed{A. \\boxed{D}}". The raw path reads the content of the outer box and peels an inner box only when it is the
    whole content, so it finds no letter (or the outer label: A in the third example). The strip removes the outer box, the
    inner box becomes the last box of the text, and the CoT path reads D. When an earlier box precedes such an answer box,
    the strip starts at the earlier one, the answer box keeps its opening token and both paths read its content the raw
    way. A box that holds nothing but another box ("\\boxed{\\boxed{D}}", also with spaces or math delimiters around the
    inner box) reads the inner box on both paths.
    Not covered either, identically on both paths: an empty "\\boxed{}" (a mention of the answer format, say) before the
    reply's only real box, in a reply that is cut inside that box ("... in \\boxed{} format. The answer is \\boxed{E").
    The strip needs a non-empty text between an opening token and a closing brace, finds none and hands over the raw reply;
    both paths then see a complete (empty) box followed by a fragment, the fragment is dropped and no answer is read. The fragment is not kept after an empty box, because the two paths would then differ when a brace pair
    follows the mention."""
    s = _unwrap_tex(str(prediction or "").translate(_PUNCT_NORMALISE), peel_boxed=False)
    spans = _boxed_spans(s)
    if len(spans) > 1 and not spans[-1][3] and _unmatched_close(s[:spans[-1][0]]) < 0:
        spans = spans[:-1]          # raw reply cut inside a later box: the last complete box is the answer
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


# ── frame policy ─────────────────────────────────────────────────────────────

def uniform_frame_positions(n: int, k: int = MAX_FRAMES) -> List[int]:
    """Positions (into a list of n frames) of the frames kept: all n when n <= k, else the k inclusive-uniform positions
    round(i * (n - 1) / (k - 1)), i = 0..k-1 (Python round) -- the rule ``run.py`` applies to a longer list."""
    if n <= k:
        return list(range(n))
    return [round(i * (n - 1) / (k - 1)) for i in range(k)]


# ── reply diagnostics ────────────────────────────────────────────────────────

_NA_RE = re.compile(r"n\s*/\s*a", re.IGNORECASE)
_NA_WRAPPING = " \t\r\n*_`\"'()[]{}<>.,;:!?"            # markdown, quotes, brackets and punctuation around the token


def is_na_reply(prediction: str) -> bool:
    """True when the text read for the answer is just "N/A" (any case; markdown, quotes, brackets and punctuation around it
    are ignored). The text read is the content of the answer box when the reply holds one and the whole reply otherwise
    (``_final_snippet``), so a raw "\\boxed{N/A}" and its stripped form "N/A" are flagged alike. Such a reply gives no
    answer, yet the letter extraction reads the capital "A" of "N/A" as option A; the flag lets an analysis count these rows.
    It never changes a score."""
    snippet, _kind = _final_snippet(prediction or "")
    return bool(_NA_RE.fullmatch(snippet.strip(_NA_WRAPPING)))


# ── sample ───────────────────────────────────────────────────────────────────

@dataclass
class EgoProxSample(BaseBenchmarkSample):
    """One EgoProx multiple-choice item. ``choices`` (letter -> option text, letter order) is appended as "A. text" lines by
    both entrypoints, so the question text itself never lists the options; ``images`` holds the item's frames in temporal
    order (absolute paths, native size)."""

    choices: Dict[str, str] = field(default_factory=dict)
    item_id: int = -1                                         # the file's id (1..2221 for multiple choice)
    group: str = ""                                           # the file's ``source``, e.g. Intention_Approx (== question_type)
    task: str = ""                                            # Intention | Exploration | Exploitation
    proximity: str = ""                                       # Approx | Relative
    source: str = ""                                          # adt | egoexo4d (inferred from the id; see ``source_of``)
    clip_cluster: str = ""                                    # frame-sharing component, "clip_<smallest item id>"
    gold_text: str = ""                                       # the gold option's text
    n_frames: int = 0
    n_options: int = 0
    frame_files: List[str] = field(default_factory=list)      # the frames as listed in the file ("Frames/<id>/00k.png")
    official_question: str = ""                               # the question line of the official user turn
    _bench_ref: Any = field(default=None, repr=False)

    @property
    def frame_sizes(self) -> List[Tuple[int, int]]:
        """Native (width, height) of every frame, read from the image headers (cached on the benchmark)."""
        if self._bench_ref is None:
            raise RuntimeError("EgoProx sample without its benchmark: native sizes are unavailable")
        return self._bench_ref.native_sizes(self.images)

    @property
    def native_size(self) -> str:
        """The distinct native sizes of the item's frames, e.g. "640x640" (joined by "+" when they differ)."""
        return "+".join(f"{w}x{h}" for w, h in sorted(set(self.frame_sizes)))

    @property
    def short_edge(self) -> int:
        return min(min(w, h) for w, h in self.frame_sizes)

    @property
    def lowres(self) -> bool:
        """Native short edge below 480 px (any frame of the item)."""
        return self.short_edge < LOWRES_SHORT_EDGE


# ── benchmark ────────────────────────────────────────────────────────────────

class EgoProxBench(BaseBenchmark):
    """EgoProx loader (multiple-choice items, eight frames each) and letter-accuracy scorer."""

    data_specific_prompt = ANSWER_PROMPT

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None, require_media: bool = True,
                 annotation_file: Optional[str] = None, allow_unpinned: bool = False):
        self.require_media = require_media            # raise when a frame file of a loaded item is missing
        self.annotation_file = annotation_file        # default: <data_path>/egoprox_test.json
        self.allow_unpinned = allow_unpinned          # load a question file whose sha256 is not the pinned one (default: raise)
        self.annotation_path = ""
        self.annotation_sha256 = ""
        self.annotation_pinned = False                # the question file is the pinned release (sha256)
        self.n_rows = 0                               # rows of the question file (all groups)
        self.chain_item_ids: List[int] = []           # Chain of Actions rows (excluded)
        self.found_counts: Dict[Tuple[str, str], int] = OrderedDict()   # (group, source) -> rows (before the filter)
        self.missing_media: List[str] = []            # frame files of loaded items that are absent
        self.snapshot_complete = False                # pinned question file, expected counts, no missing frame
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
            with ThreadPoolExecutor(max_workers=MEDIA_WORKERS) as pool:
                for p, wh in zip(todo, pool.map(self._probe_size, todo, chunksize=32)):
                    self._size_cache[p] = wh
        else:
            for p in todo:
                self._size_cache[p] = self._probe_size(p)
        return [self._size_cache[p] for p in paths]

    def warm_sizes(self, samples: Optional[Sequence[EgoProxSample]] = None) -> None:
        """Read the headers of every frame of ``samples`` (default: the loaded samples) in one batch."""
        self.native_sizes([p for s in (self.data if samples is None else samples) for p in s.images])

    # ── loading ──────────────────────────────────────────────────────────

    def _wants(self, group: str, task: str, proximity: str, source: str) -> bool:
        """question_type filter: a group, a task, a proximity type or a source, case-insensitively."""
        if not self.question_type_filter:
            return True
        wanted = {str(q).strip().lower() for q in self.question_type_filter}
        return bool({group.lower(), task.lower(), proximity.lower(), source.lower()} & wanted)

    def _parse_row(self, row: Mapping[str, Any]) -> EgoProxSample:
        """One multiple-choice row of the question file -> sample. Raises ValueError on any deviation from the released
        message structure, so a changed release is noticed instead of being parsed loosely."""
        item_id = row["id"]
        if isinstance(item_id, bool) or not isinstance(item_id, int) or item_id < 1:
            raise ValueError(f"EgoProx: unexpected item id {item_id!r}")
        group = str(row["source"])
        where = f"item {item_id} ({group})"
        task, _, proximity = group.partition("_")
        turns = row.get("data")
        if (not isinstance(turns, list) or len(turns) != 2 or [t.get("role") for t in turns] != ["system", "user"]
                or not all(isinstance(t.get("content"), list) for t in turns)):
            raise ValueError(f"EgoProx: {where} does not hold one system and one user turn")
        system = turns[0]["content"]
        if len(system) != 1 or system[0].get("type") != "text" or system[0].get("text") != OFFICIAL_SYSTEM_PROMPT:
            raise ValueError(f"EgoProx: {where} carries a system prompt other than the released multiple-choice prompt")
        content = turns[1]["content"]
        kinds = [c.get("type") for c in content]
        n_img = len(kinds) - 1
        if n_img < 1 or kinds != ["image"] * n_img + ["text"]:
            raise ValueError(f"EgoProx: {where} user turn is not a run of images followed by one text ({kinds})")
        frame_files: List[str] = []
        numbers: List[int] = []
        for c in content[:-1]:
            rel = str(c.get("image", ""))
            m = _FRAME_RE.fullmatch(rel)
            if not m or int(m.group(1)) != item_id:
                raise ValueError(f"EgoProx: {where} lists the frame {rel!r} (expected Frames/{item_id}/<nnn>.png)")
            frame_files.append(rel)
            numbers.append(int(m.group(2)))
        if numbers != sorted(set(numbers)):
            raise ValueError(f"EgoProx: {where} frames are not listed in ascending order without repeats ({numbers})")
        text = content[-1].get("text")
        if not isinstance(text, str) or not text.endswith(OFFICIAL_ANSWER_TAIL):
            raise ValueError(f"EgoProx: {where} user text does not end with the released answer-format tail")
        m = _MC_TEXT_RE.match(text[: -len(OFFICIAL_ANSWER_TAIL)])
        if not m:
            raise ValueError(f"EgoProx: {where} user text is not one question line followed by the lines 'A. ..' to 'E. ..'")
        official_question = m.group(1).strip()
        choices: Dict[str, str] = OrderedDict((L, m.group(k).strip()) for k, L in enumerate(_LETTERS, 2))
        if not official_question or any(not t for t in choices.values()):
            raise ValueError(f"EgoProx: {where} has an empty question or option")
        gold = str(row.get("correct_option", "")).strip().upper()
        if gold not in choices:
            raise ValueError(f"EgoProx: {where} gold {row.get('correct_option')!r} is not one of its options {list(choices)}")

        keep = uniform_frame_positions(len(frame_files), MAX_FRAMES)
        frame_files = [frame_files[p] for p in keep]
        return EgoProxSample(
            sample_id=sample_id_of(item_id),
            question=f"{QUESTION_PREAMBLE}\n\n{official_question}",
            question_type=group,
            images=[os.path.join(self.data_path, *rel.split("/")) for rel in frame_files],
            answer=gold,
            choices=choices,
            item_id=item_id,
            group=group,
            task=task,
            proximity=proximity,
            source=source_of(item_id),
            clip_cluster=clip_cluster_of(item_id),
            gold_text=choices[gold],
            n_frames=len(frame_files),
            n_options=len(choices),
            frame_files=frame_files,
            official_question=official_question,
            _bench_ref=self,
        )

    def _missing_frames(self, samples: Sequence[EgoProxSample]) -> List[str]:
        """Frame files (relative to the data root) of ``samples`` that are not on disk -- one directory listing per item."""
        def probe(s: EgoProxSample) -> List[str]:
            try:
                present = set(os.listdir(os.path.dirname(s.images[0])))
            except OSError:
                present = set()
            return [rel for rel in s.frame_files if rel.rsplit("/", 1)[-1] not in present]

        with ThreadPoolExecutor(max_workers=MEDIA_WORKERS) as pool:
            return [rel for miss in pool.map(probe, samples, chunksize=32) for rel in miss]

    def read_data(self) -> None:
        self.data_path = os.path.abspath(self.data_path)
        path = os.path.abspath(self.annotation_file) if self.annotation_file else os.path.join(self.data_path, ANNOTATION_FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"EgoProx question file not found: {path}. Copy data/{ANNOTATION_FILE} of https://github.com/lijinzhao30/Egoprox "
                f"into {self.data_path}/ and unpack Frames.tar (HF lijinzhao30/EgoProx) there, so that "
                f"{self.data_path}/{FRAMES_DIR}/<id>/001.png exists")
        with open(path, "rb") as f:
            blob = f.read()
        self.annotation_path = path
        self.annotation_sha256 = hashlib.sha256(blob).hexdigest()
        self.annotation_pinned = self.annotation_sha256 == ANNOTATION_SHA256
        if not self.annotation_pinned and not self.allow_unpinned:
            raise ValueError(
                f"EgoProx: {path} has sha256 {self.annotation_sha256}, not the pinned release {ANNOTATION_SHA256}. The source "
                f"rule (ids <= {ADT_MAX_ID} = ADT), the clip clusters and the expected counts describe that release only, and "
                f"sample ids would silently point at other questions or answers. Restore the official file, or pass "
                f"allow_unpinned=True to load this one (the results then carry annotation_pinned False)")
        rows = json.loads(blob.decode("utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"EgoProx: {path} is not a list of items")
        self.n_rows = len(rows)

        for key in EXPECTED_COUNTS:
            self.found_counts[key] = 0
        seen = set()
        for row in rows:
            if not isinstance(row, dict) or "id" not in row or "source" not in row:
                raise ValueError(f"EgoProx: a row of {path} lacks id / source")
            if row["id"] in seen:
                raise ValueError(f"EgoProx: duplicate item id {row['id']!r}")
            seen.add(row["id"])
            group = str(row["source"])
            if group == CHAIN_GROUP:
                self.chain_item_ids.append(row["id"])
                continue
            if group not in GROUPS:
                raise ValueError(f"EgoProx: item {row['id']} has an unknown group {group!r}; known: {GROUPS + [CHAIN_GROUP]}")
            sample = self._parse_row(row)
            cell = (sample.group, sample.source)
            self.found_counts[cell] = self.found_counts.get(cell, 0) + 1
            if self._wants(sample.group, sample.task, sample.proximity, sample.source):
                self.data.append(sample)

        counts_ok = (self.n_rows == EXPECTED_ROWS and len(self.chain_item_ids) == EXPECTED_CHAIN
                     and dict(self.found_counts) == dict(EXPECTED_COUNTS))
        if not self.annotation_pinned:
            print(f"[EgoProxBench] WARNING: {path} (sha256 {self.annotation_sha256[:12]}...) is not the pinned release "
                  f"({ANNOTATION_SHA256[:12]}...); the source rule (ids <= {ADT_MAX_ID} = ADT) and the clip clusters are pinned to "
                  f"that release and may not describe this file")
        if not counts_ok:
            deficits = {f"{g}/{s}": f"{self.found_counts.get((g, s), 0)}/{v}" for (g, s), v in EXPECTED_COUNTS.items()
                        if self.found_counts.get((g, s), 0) != v}
            extra = {f"{g}/{s}": v for (g, s), v in self.found_counts.items() if (g, s) not in EXPECTED_COUNTS}
            print(f"[EgoProxBench] WARNING: {self.n_rows} rows ({len(self.chain_item_ids)} Chain of Actions), the pinned release "
                  f"has {EXPECTED_ROWS} ({EXPECTED_CHAIN}); found/expected per cell: {deficits}; unexpected cells: {extra}")

        self.missing_media = self._missing_frames(self.data)
        self.snapshot_complete = self.annotation_pinned and counts_ok and not self.missing_media
        if self.missing_media:
            msg = (f"EgoProx: {len(self.missing_media)} frame files of {len({r.split('/')[1] for r in self.missing_media})} loaded "
                   f"items are missing under {os.path.join(self.data_path, FRAMES_DIR)} (first: {self.missing_media[:4]}); "
                   f"Frames.tar is not (fully) unpacked")
            if self.require_media:
                raise FileNotFoundError(msg)
            print(f"[EgoProxBench] WARNING: {msg}")
        print(f"[EgoProxBench] Loaded {len(self.data)} multiple-choice items ({self.n_rows} rows, {len(self.chain_item_ids)} "
              f"Chain of Actions rows excluded) from {path}")

    # ── scoring ──────────────────────────────────────────────────────────

    def extract_answer(self, prediction: str) -> str:
        """Return the predicted option letter (A-E) or "" if unparsable (the option-text fallback needs the sample)."""
        return extract_letter(prediction)[0]

    def score_item(self, sample: EgoProxSample, prediction: str) -> Dict[str, Any]:
        letter, rule = resolve_choice(prediction or "", dict(getattr(sample, "choices", {}) or {}))
        gold = str(sample.answer).strip().upper()
        ok = bool(letter) and letter == gold
        return {"gold": gold, "parsed": letter, "parsed_rule": rule, "correct": ok, "score": 1.0 if ok else 0.0,
                "reply_is_na": is_na_reply(prediction or "")}

    def evaluate_single(self, sample: BaseBenchmarkSample, prediction: str) -> Optional[float]:
        return self.score_item(sample, prediction)["score"]

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        """Item (micro) accuracy over self.data, the unweighted mean of the six leaderboard columns, and group / task /
        proximity / source / cell / lowres tables."""
        tables: Dict[str, Dict[str, Dict[str, int]]] = {k: {} for k in ("group", "task", "proximity", "source", "cell", "lowres")}
        detailed: List[Dict[str, Any]] = []
        missing = unparsed = 0
        gold_counts: Dict[str, int] = {}
        gold_counts_group: Dict[str, Dict[str, int]] = {}

        def _bump(name: str, key: str, ok: bool) -> None:
            st = tables[name].setdefault(key, {"correct": 0, "total": 0})
            st["total"] += 1
            st["correct"] += int(ok)

        try:
            self.warm_sizes()
            sizes_ok = True
        except Exception as exc:  # noqa: BLE001 -- scoring must not die on an unreadable frame
            sizes_ok = False
            print(f"[EgoProxBench] WARNING: native sizes could not be read for every frame ({type(exc).__name__}: {exc}); the "
                  f"affected rows carry native_size '' and lowres None")

        def _size_fields(sample: EgoProxSample) -> Tuple[str, Optional[bool]]:
            if sizes_ok:
                return sample.native_size, bool(sample.lowres)
            try:
                return sample.native_size, bool(sample.lowres)
            except Exception:  # noqa: BLE001
                return "", None

        for s in self.data:
            raw = get_prediction(predictions, s.sample_id, default=None)
            if raw is None:
                missing += 1
                raw = ""
            r = self.score_item(s, raw)
            if not r["parsed"]:
                unparsed += 1
            native_size, lowres = _size_fields(s)
            gold_counts[r["gold"]] = gold_counts.get(r["gold"], 0) + 1
            gc = gold_counts_group.setdefault(s.group, {})
            gc[r["gold"]] = gc.get(r["gold"], 0) + 1
            _bump("group", s.group, r["correct"])
            _bump("task", s.task, r["correct"])
            _bump("proximity", s.proximity, r["correct"])
            _bump("source", s.source, r["correct"])
            _bump("cell", f"{s.group}/{s.source}", r["correct"])
            _bump("lowres", str(lowres), r["correct"])
            detailed.append({
                "sample_id": s.sample_id, "item_id": s.item_id, "group": s.group, "task": s.task, "proximity": s.proximity,
                "source": s.source, CLUSTER_KEY: s.clip_cluster, "n_frames": s.n_frames, "n_options": s.n_options,
                "native_size": native_size, "lowres": lowres, "gold": r["gold"], "gold_text": s.gold_text,
                "parsed": r["parsed"], "parsed_rule": r["parsed_rule"], "reply_is_na": r["reply_is_na"],
                "correct": r["correct"], "score": r["score"], "prediction": raw,
            })

        def _majority(counts: Dict[str, int]) -> str:
            return max(counts, key=lambda k: (counts[k], -_LETTERS.index(k))) if counts else ""

        def _table(name: str, order: List[str]) -> Dict[str, Dict[str, Any]]:
            stats = tables[name]
            keys = [k for k in order if k in stats] + sorted(set(stats) - set(order))
            return {k: {"accuracy": stats[k]["correct"] / max(stats[k]["total"], 1),
                        "correct": stats[k]["correct"], "total": stats[k]["total"]} for k in keys}

        total = len(detailed)
        correct = sum(int(d["correct"]) for d in detailed)
        chance = 1.0 / len(_LETTERS)
        group_table = _table("group", GROUPS)
        for g, row in group_table.items():
            gc = gold_counts_group.get(g, {})
            maj = _majority(gc)
            task, _, proximity = g.partition("_")
            row.update({"task": task, "proximity": proximity, "chance": chance, "majority_letter": maj,
                        "majority_letter_accuracy": (gc[maj] / row["total"]) if maj else 0.0,
                        "gold_letter_counts": {L: gc[L] for L in sorted(gc)}})
        macro_vals = [group_table[g]["accuracy"] for g in GROUPS if g in group_table]
        best_letter = _majority(gold_counts)
        results: Dict[str, Any] = {
            "total_samples": total,
            "correct_samples": correct,
            "overall_accuracy": correct / max(total, 1),
            "overall_macro6": (sum(macro_vals) / len(macro_vals)) if macro_vals else 0.0,
            "macro_n_groups": len(macro_vals),        # 6 when every group is loaded
            "primary_metric": "overall_accuracy",
            "overall_aggregation": ("overall_accuracy = micro letter accuracy over the loaded multiple-choice items (the "
                                    "item-level statistic of a paired comparison); overall_macro6 = unweighted mean of the "
                                    "six group accuracies, the paper's leaderboard columns (the paper reports the columns "
                                    "and no overall number); strata are plain means; Chain of Actions is excluded"),
            "n_items": total,
            "missing_predictions": missing,           # ids absent from the prediction dict (scored 0, also counted as unparsed)
            "unparsed_predictions": unparsed,         # predictions (incl. empty / missing) that yield no option letter
            "parsed_rule_counts": dict(sorted(Counter(d["parsed_rule"] for d in detailed).items())),   # rule -> rows
            "na_replies": sum(1 for d in detailed if d["reply_is_na"]),                  # rows whose answer text is just "N/A"
            "na_replies_credited": sum(1 for d in detailed if d["reply_is_na"] and d["correct"]),     # ... scored 1 (gold A)
            "chance_accuracy": chance,
            "gold_letter_prior": {
                "counts": {L: gold_counts[L] for L in sorted(gold_counts)},
                "best_constant_letter": best_letter,
                "best_constant_accuracy": (gold_counts[best_letter] / total) if total else 0.0,
                "per_group": {g: {L: gold_counts_group[g][L] for L in sorted(gold_counts_group[g])}
                              for g in GROUPS if g in gold_counts_group},
            },
            "per_group": group_table,
            "n_per_group": {g: v["total"] for g, v in group_table.items()},
            "per_task": _table("task", TASKS),
            "per_proximity": _table("proximity", PROXIMITIES),
            "per_source": _table("source", SOURCES),
            "per_group_source": _table("cell", [f"{g}/{s}" for (g, s) in EXPECTED_COUNTS]),
            "per_lowres": _table("lowres", ["False", "True"]),
            "lowres_items": sum(1 for d in detailed if d["lowres"]),
            "native_size_counts": dict(sorted(Counter(d["native_size"] for d in detailed).items())),
            "size_probe_failures": sum(1 for d in detailed if d["lowres"] is None),
            "cluster_key": CLUSTER_KEY,
            "n_clip_clusters": len({d[CLUSTER_KEY] for d in detailed}),
            "excluded_chain_of_actions_items": len(self.chain_item_ids),
            "annotation_sha256": self.annotation_sha256,
            "annotation_pinned": self.annotation_pinned,       # the question file is the pinned release
            "snapshot_complete": self.snapshot_complete,       # pinned question file, expected counts, no missing frame
            "detailed_results": detailed,
        }
        if output_dir:
            write_results_summary(output_dir, results)
            write_json(os.path.join(output_dir, "results_details.json"), detailed)
        self.pretty_print_results(results)
        return results

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        print(f"\n{'=' * 78}")
        print("EgoProx Results (multiple choice; Chain of Actions excluded)")
        print(f"{'=' * 78}")
        print(f"Items: {results['total_samples']}  Correct: {results['correct_samples']}  "
              f"Accuracy (micro, primary): {results['overall_accuracy'] * 100:.2f}%  "
              f"Macro-6: {results['overall_macro6'] * 100:.2f}% ({results['macro_n_groups']} groups)  (chance 20.0%, majority-letter "
              f"{results['gold_letter_prior']['best_constant_accuracy'] * 100:.1f}%, unparsed {results['unparsed_predictions']}, "
              f"missing {results['missing_predictions']}, lowres items {results.get('lowres_items')}, "
              f"clip clusters {results.get('n_clip_clusters')})")
        table = results.get("per_group", {})
        if table:
            print(f"\n{'Group':<24s} {'Acc':>8s} {'Major.':>7s} {'Correct':>8s} {'Total':>6s}")
            print(f"{'-' * 24} {'-' * 8} {'-' * 7} {'-' * 8} {'-' * 6}")
            for name, st in table.items():
                print(f"{name:<24s} {st['accuracy'] * 100:>7.2f}% {st['majority_letter_accuracy'] * 100:>6.1f}% "
                      f"{st['correct']:>8d} {st['total']:>6d}")
        for title, key in (("Task", "per_task"), ("Proximity", "per_proximity"), ("Source", "per_source"),
                           ("Low resolution", "per_lowres")):
            table = results.get(key, {})
            if not table:
                continue
            print(f"\n{title:<24s} {'Acc':>8s} {'Correct':>8s} {'Total':>6s}")
            print(f"{'-' * 24} {'-' * 8} {'-' * 8} {'-' * 6}")
            for name, st in table.items():
                print(f"{name:<24s} {st['accuracy'] * 100:>7.2f}% {st['correct']:>8d} {st['total']:>6d}")
        print(f"{'=' * 78}\n")
