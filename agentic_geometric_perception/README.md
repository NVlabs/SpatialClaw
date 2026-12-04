<div align="center">

# Agentic Geometric Perception

[Seokju Cho](https://seokju-cho.github.io)<sup>1,4</sup>, [Chan Hee Song](https://chanh.ee)<sup>1</sup>, [Abhishek Badki](https://research.nvidia.com/person/abhishek-badki)<sup>1</sup>, [Hang Su](https://suhangpro.github.io)<sup>1</sup>, [Bowen Wen](https://wenbowen123.github.io)<sup>1</sup>, [Ryo Hachiuma](https://ryohachiuma.github.io)<sup>1</sup>, [Byung-Kwan Lee](https://byungkwanlee.github.io/ByungKwanLee-CV/)<sup>1</sup>, [Siyi Chen](https://chicychen.github.io)<sup>2</sup>,<br/>
[Valts Blukis](https://research.nvidia.com/person/valts-blukis)<sup>1</sup>, [Chiao-An Yang](https://www.ca-joe-yang.com/)<sup>3</sup>, [Sifei Liu](https://sifeiliu.net)<sup>1</sup>, [Stan Birchfield](https://sbirchfield.github.io)<sup>1</sup>, [Jan Kautz](https://jankautz.com)<sup>1</sup>, [Seungryong Kim](https://cvlab.kaist.ac.kr)<sup>4</sup>, [Yu-Chiang Frank Wang](https://vllab.ee.ntu.edu.tw/ycwang.html)<sup>1</sup>, [Min-Hung Chen](https://minhungchen.netlify.app)<sup>1</sup>

<sup>1</sup>NVIDIA &nbsp;·&nbsp; <sup>2</sup>University of Michigan, Ann Arbor &nbsp;·&nbsp; <sup>3</sup>Purdue University &nbsp;·&nbsp; <sup>4</sup>KAIST

[Project page](https://agentic-geometric-perception.github.io) &nbsp;·&nbsp; [Paper](https://arxiv.org/abs/2612.06322) &nbsp;·&nbsp; [Citation](#citation)

</div>

---

Existing geometric perception methods rely on a fixed inference procedure designed in advance, limiting their ability
to handle challenging or unexpected inputs. Instead, we let an agent search over the inference procedure itself. Given
a single input and existing vision models as tools, the agent writes, executes, and refines a tailored program for that
input without any task-specific training.

Across 12 tasks, the agent with GPT-6 Astra is more accurate than the strongest existing method in 15 of 16 benchmark
settings, by up to 5.8×.

## A formulation that searches over the inference procedure

| | Feed-forward | Test-time optimization | Agentic geometric perception |
|---|---|---|---|
| **Designed in advance** | The network and its weights | The variables and the objective | The set of tools |
| **Determined at inference** | Nothing | The values of the variables | The program |
| **Criterion for accepting a result** | No explicit criterion | The predefined objective | Signals chosen for the input, such as agreement between independent tools, geometric consistency, or a comparison of a rendered hypothesis with the image |
| **On an unexpected input** | May not recognize that its prediction is unreliable | Remains confined to its objective and initialization | Can pivot to a different source of evidence or geometric cue |

Recorded agent sessions for every task, including failure cases, can be replayed on the
[project page](https://agentic-geometric-perception.github.io).

## Implementation

The setup is intentionally minimal and shared across all tasks, so that gains stem from the formulation rather than
task-specific engineering.

| | |
|---|---|
| **Agent** | An unmodified, off-the-shelf coding agent in a non-interactive session at its highest reasoning effort |
| **Environment** | One fresh, isolated container per sample with one H100 GPU. Inputs are mounted read-only |
| **Tools** | The same existing models for every task, with official code and released weights, plus a headless renderer, COLMAP, and scientific Python |
| **Task description** | The task, the input and output formats, the coordinate conventions, the metric, the tools, and a validator of the output format. No few-shot examples and no task-specific strategy |
| **Network** | The container reaches only the endpoint of the language model. Nothing can be downloaded or installed |
| **Ground truth** | Absent from the container and the validator. The output is scored outside the container after the session |
| **Budget** | 60 minutes for image and image-pair tasks, 90 minutes for video tasks, 3 hours for human motion and view synthesis. At the limit the session is stopped and the output on disk is scored |

| Coding agent | Language model | Version |
|---|---|---|
| Codex | GPT-6 Astra | `codex-cli 0.166.0` |
| Claude Code | Claude Opus 5.5 | `2.1.322` |
| Antigravity CLI | Gemini 4 Argon | `1.5.8` |
| Kimi Code | Kimi K3.1 Pro | `2.5.3` |

| Tool | Type | Tool | Type |
|---|---|---|---|
| VGGT-Ω | Multi-view reconstruction | FoundationStereo | Stereo matching |
| MoGe-3 | Monocular geometry | SEA-RAFT<sup>†</sup> | Optical flow |
| GeoCalib | Camera calibration | LightGlue | Feature matching |
| DPV-SLAM | Visual SLAM | SAM 3 | Segmentation |
| CoTracker3 | Point tracking | SAM 3D Body | Human body mesh |
| AllTracker | Point tracking | MediaPipe | Hand landmarks |

<sup>†</sup> Provided for optical flow only.

## Results with four language models

Main metric of each benchmark setting. Scores in bold are more accurate than the strongest existing method.

| Task | Benchmark | Metric | Strongest existing method | GPT-6 Astra | Claude Opus 5.5 | Gemini 4 Argon | Kimi K3.1 Pro |
|---|---|---|---|---:|---:|---:|---:|
| Relative rotation | MegaUnScene | MRE ↓ | VGGT-Ω 11.99 | **7.78** | **8.53** | **7.03** | **10.31** |
| Camera intrinsics | InFlux | f<sub>x</sub> recall ↑ | VGGT-Ω 41.3 | **68.3** | **56.1** | **43.6** | 30.4 |
| Visual odometry | Princeton365 | ATE ↓ | DROID-SLAM 22.8 | **13.5** | **16.3** | **14.2** | **20.5** |
| 3D point tracking | TAPVid-3D | 3D-AJ ↑ | ARROW 26.4 | **36.0** | **30.9** | **30.8** | 25.2 |
| 2D point tracking | EgoPoints | δ<sub>avg</sub> ↑ | AllTracker 58.9 | **69.6** | **65.0** | **66.7** | **64.6** |
| 2D point tracking | ITTO-MOSE | AJ ↑ | AllTracker 43.0 | **49.2** | **44.9** | **47.5** | 41.8 |
| 6D object pose | EgoXtreme, with boxes | ADD(-S) ↑ | PicoPose<sup>∗</sup> 61.3 | **79.2** | **73.6** | **75.9** | 59.9 |
| 6D object pose | EgoXtreme, without boxes | ADD(-S) ↑ | PicoPose<sup>∗</sup> 34.4 | **70.8** | **65.1** | **65.1** | **44.3** |
| Human motion | EMDB-2 | W-MPJPE ↓ | DuoMo 171.6 | **132.4** | **139.0** | **138.0** | 172.4 |
| Metric depth | HAMMER | δ<sub>1</sub> ↑ | Depth Anything 3 71.4 | 68.6 | **74.3** | 66.4 | 68.9 |
| Metric depth | DIODE | δ<sub>1</sub> ↑ | MoGe-3 74.8 | **76.6** | **79.4** | **79.1** | **77.2** |
| Stereo matching | LayeredFlow | EPE ↓ | S²M² 4.29 | **0.87** | **1.27** | **1.36** | 6.97 |
| Optical flow | LayeredFlow | EPE ↓ | WAFT 12.77 | **2.21** | **6.03** | **6.02** | 17.86 |
| Dynamic view synthesis | NVIDIA Dynamic Scenes | PSNR ↑ | SplineGS 27.21 | **28.03** | **27.60** | 27.13 | 26.29 |
| Static view synthesis | Mip-NeRF 360, 12 views | PSNR ↑ | StereoGS 20.51 | **21.66** | **21.61** | **20.96** | 19.51 |
| Static view synthesis | Mip-NeRF 360, 24 views | PSNR ↑ | StereoGS 24.25 | **25.22** | **25.17** | **24.77** | 22.81 |

<sup>∗</sup> Followed by the MegaPose refiner.

With GPT-6 Astra, Claude Opus 5.5, or Gemini 4 Argon, the agent is more accurate than the strongest existing method on
nearly every benchmark (15, 16, and 14 of 16 settings). The open-weight Kimi K3.1 Pro is more accurate in only 5 of 16,
which indicates that the search depends strongly on the reasoning capability of the language model. Gains are smallest
on single-view metric depth, where one uncalibrated image offers few independent cues for verifying the scale.

## What explains the improvement

- **Selecting among existing methods is not enough.** An oracle that picks the best of the three strongest existing
  methods for every input with the ground truth still trails the agent in 12 of 15 settings.
- **A single program per task is not enough.** A fixed program that the agent writes once per task from up to ten
  labeled examples is less accurate than per-sample inference in 13 of 15 settings.
- **The language model alone is not enough.** Without code execution or tools, GPT-6 Astra trails the strongest
  existing method on 6 of 7 benchmarks. With code execution but no learned model, the agent already surpasses it on
  nearly every benchmark, and the vision tools add further accuracy.
- **The agent needs evidence that can identify errors.** On 6 of 10 benchmarks the agent refines nearly every sample
  and adds almost no error. On relative rotation, visual odometry, and metric depth it also degrades some accurate
  predictions of its tools.
- **The programs connect tasks through geometry.** The agent routinely calls models built for other tasks, for example
  GeoCalib in 99% of the relative rotation sessions and FoundationStereo in all static view synthesis sessions, and
  links their outputs with bundle adjustment, robust estimation, PnP, and render-and-compare verification.

The agent takes minutes to tens of minutes per sample. It is therefore suited to difficult inputs where accuracy
matters more than latency, and to offline pseudo-labeling for feed-forward models.

## Reproduction prompt

The method is an unmodified coding agent in a container of existing models, so the setting is fully specified by the
prompt below. Give it to a coding agent on a machine with an NVIDIA GPU and a container runtime.

````text
Build the harness of the paper "Agentic Geometric Perception" on this machine for one task. Ask me for any field
that is missing, and stop instead of substituting anything you cannot do.

TASK         = <a row of the table "Tasks" below>
DATA_DIR     = <where the benchmark is>
AGENT        = <codex | claude | antigravity | kimi, pinned to the version in the README>
LLM_ENDPOINT = <base URL, and the environment variable that holds the API key>

For every sample, start a fresh container, let the unmodified agent work on that one sample until it writes an
output, and score the output outside the container.

1. Image, the same for every task. CUDA and Python 3 with numpy, scipy, opencv, pillow, matplotlib, scikit-image,
   scikit-learn, pandas, networkx, trimesh, open3d, torch, kornia, numba, pycolmap, pyceres, gtsam, gsplat,
   nvdiffrast, lpips. colmap, ffmpeg, ImageMagick, headless Blender 4.2, and the CUDA compiler. Official code in
   /opt/src and released weights in /opt/weights of VGGT-Omega, MoGe-3 (ViT-L, ViT-G), GeoCalib, DPV-SLAM,
   CoTracker3 (offline, online), AllTracker, FoundationStereo, LightGlue (SuperPoint, ALIKED, SIFT, DISK), SAM 3,
   SAM 3D Body, and the MediaPipe hand landmarker. SEA-RAFT for optical flow only. No other learned model.
2. Tools, read-only at /opt/xtools and on PYTHONPATH. xmodels/<model>.py is a thin documented wrapper per model
   that returns its outputs as arrays, with no post-processing beyond the official code. <task>/ reads the input,
   writes and visualizes the output, and validates its format with `python3 -m <task>.check <output>`, without
   access to the ground truth. <task>/baseline.py exists only where the table lists a default pipeline.
   blender_render.py renders a point cloud or mesh from an OpenCV camera.
3. Task description, /work/AGENTS.md, identical for all samples and agents, 800 to 1,350 words. Follow the
   relative rotation description in the README. Its parts are Inputs, Output (format, conventions, validator, and
   a short reasoning.md), Tools (task helpers, then the shared list with one sentence and the approximate runtime
   per model), Evaluation (the metric), and Rules (do not obtain the ground truth, and the time limit). Copy the
   shared part word for word. No examples, no strategy, no statement of which tool is best.
4. Session. One GPU. Mount /work with the read-only inputs, /logs, /opt/xtools, and /opt/weights. Run the agent
   non-interactively in /work at its highest reasoning effort, with approvals, web search, and image generation
   disabled. The only message is
     Read AGENTS.md in the current directory and complete the task. You must finish by writing a valid <output>.
   with the input images attached, or followed by "Start by viewing these images: <paths>." if the agent cannot
   take attachments. When the agent tries to stop without an output that passes the validator, a Stop hook replies
     You have not submitted a valid answer: <output> is missing or fails `<check>`. Do not stop. Write your best
     answer to <output> as specified in AGENTS.md and validate it with `<check>`.
   at most 4 times. Send nothing else. Kill the container at the time limit and keep what is on disk. Save the
   event stream, the agent version, and the wall-clock time.
5. Isolation. The only reachable address is a local relay to LLM_ENDPOINT. The code the agent runs cannot call
   the language model. The ground truth, annotations, and results of other methods are never mounted. Verify all
   three from inside a session.
6. Scoring. For a subset, shuffle the split with random seed 0 and take the first N samples. Score on the host
   with the official evaluation code. A sample without a valid output gets the worst score, such as 180 degrees
   for relative rotation. Report the main metric over all selected samples and keep the per-sample scores.

Order of work. (a) Build the image and run every model once inside it without network. (b) Run the default
pipeline or the strongest tool through the same runner and scorer, and match its published score. (c) Run the
agent on 2 samples and check the isolation, the Stop hook, and the time limit in the logs. (d) Tell me the
estimated cost, then run all samples. Do not tune the description on the benchmark, add tools, or change the limit.

Tasks (benchmark | samples | main metric | default pipeline | limit in minutes)
- Relative rotation | MegaUnScene, 100 pairs without overlap of UnScenePairs-t | MRE | VGGT-Omega | 60
- Camera intrinsics | InFlux, 100 validation videos, 50 of InFlux and 50 real of InFlux++ | fx recall at 10% | GeoCalib per frame | 90
- Visual odometry | Princeton365 validation, intrinsics given | ATE after Sim(3) alignment | DPV-SLAM | 90
- 3D point tracking | TAPVid-3D minival, 150 videos, queries and intrinsics given, median scaling | 3D-AJ | CoTracker3 and MoGe-3 | 90
- 2D point tracking | EgoPoints, 100 of 517 sequences, and ITTO-MOSE, 44 videos | delta_avg and AJ | CoTracker3 or AllTracker | 90
- 6D object pose | EgoXtreme validation, 100 undistorted images, CAD models and intrinsics given, with or without 2D boxes | ADD(-S) recall at 0.3 diameter | none | 60
- Human motion | EMDB-2, 25 sequences, GVHMR protocol, person boxes and intrinsics given | W-MPJPE | SAM 3D Body per frame | 180
- Metric depth | HAMMER and DIODE, 100 images each, no intrinsics, no alignment | delta_1 | none | 60
- Stereo matching | LayeredFlow, 100 rectified validation pairs | EPE at first-surface points | none | 60
- Optical flow | LayeredFlow, frame pairs of 100 validation scenes | EPE at first-surface points | none | 60
- Dynamic view synthesis | NVIDIA Dynamic Scenes, 7 scenes, DynNeRF protocol, cameras given | PSNR | none | 180
- Static view synthesis | Mip-NeRF 360, 7 scenes, 12 or 24 views, FSGS protocol, cameras given, 1/8 resolution | PSNR | none | 180
````

<details>
<summary><b>Task description the agent receives for relative rotation</b></summary>

Identical for all samples and all agents, abridged where marked. The part from "You have one H100 GPU" to "already in
the container" is shared by all tasks.

````markdown
# Task: estimate the relative camera rotation between two photos

## Inputs

`/work` contains two photos of the same real-world place (both are attached to this conversation):

- `image_1.jpg` — taken by camera 1
- `image_2.jpg` — taken by camera 2

They are Internet photos (different photographers, cameras, times, lighting). The two views may overlap
a lot, a little, or not at all.

## Output (required)

`/work/pose.txt` — the 3x3 rotation matrix `R_rel` of camera 2 relative to camera 1: three lines, three
space-separated numbers each. Validate it with:

```
python3 -m megaunscene.check /work/pose.txt
```

Conventions:

- Cameras use the OpenCV frame: x right, y down, z forward (optical axis).
- With `R1`, `R2` the world-to-camera rotations, `R_rel = R2 @ R1.T`. It maps a direction expressed in
  camera-1 coordinates into camera-2 coordinates.
- Example: if camera 2 stands at the same spot and turns right (yaw) by θ, then
  `R_rel = [[cos θ, 0, -sin θ], [0, 1, 0], [sin θ, 0, cos θ]]`.

A missing or invalid `pose.txt` counts as a failure. Also write a short `/work/reasoning.md` (what you did,
the evidence you relied on, how confident you are).

## Tools

Helpers for this task, `import megaunscene` (in `/opt/xtools`, on PYTHONPATH; the docstrings describe arguments
and outputs):

| module | what it gives | approx. time |
|---|---|---|
| `megaunscene.baseline` | VGGT-Omega `R_rel` of the two photos, written to `/work/pose.txt` | seconds |
| `megaunscene.render` | renders a point cloud (.npz with `world_points`, `colors`, or a .ply) from any OpenCV camera | seconds |
| `megaunscene.check` | validates a submission | – |

You have one H100 GPU (80 GB). Several GPU processes can run on it at the same time
(e.g. in the background), and time is limited, so independent steps can run in parallel while you work on others.

Models (`/opt/xtools` is on PYTHONPATH; the docstrings describe arguments and outputs; weights are in
`/opt/weights/` and load without a download):

| module | what it gives | approx. time |
|---|---|---|
| `xmodels.vggt_omega` | VGGT-Omega: camera poses, intrinsics and depth (+ world points) for a set of images in one pass; depth is not metric; ≤ ~300 images per call | 10–60 s per call |
| `xmodels.moge` | MoGe-3: per-image metric depth, normals, camera-frame points and field of view (given or estimated); `vitl` / `vitg` | ~0.3 s per image |
| `xmodels.cotracker` | CoTracker3: 2D point tracks over a clip, both temporal directions, with visibility and confidence; `offline` / `online` | 10–60 s per clip |
| `xmodels.alltracker` | AllTracker: 2D point tracks read from dense flow fields between a query frame and every other frame, with confidence | seconds–minutes per clip |
| `xmodels.dpvslam` | DPV-SLAM (DPVO + loop closure): camera trajectory of a video with known intrinsics, up to scale | 20–25 frames/s |
| `xmodels.foundation_stereo` | FoundationStereo: disparity of a rectified stereo pair | seconds |
| `xmodels.sam3` | SAM 3: masks of every instance matching a text phrase, or the mask of the object at given points / in a given box | ~20 s per call + ~1 s per image |
| `xmodels.sam3d_body` | SAM 3D Body: single-image 3D body of a person box with known intrinsics, as neutral SMPL in the camera frame | ~1 min load, then ~0.4 s per person |
| `xmodels.hands` | MediaPipe hand landmarker: hands in an image, 21 keypoints each | ~20 ms per image |
| `lightglue` | LightGlue feature matching with SuperPoint, ALIKED, SIFT or DISK keypoints (`from lightglue import LightGlue, SuperPoint, ALIKED`) | < 1 s per pair |
| `geocalib` | GeoCalib: focal length and gravity direction of a single image (`from geocalib import GeoCalib`) | ~1 s per image |

Model sources are in `/opt/src/` and the paths named in the `xmodels` modules.
Blender 4.2 (headless): `blender -b --factory-startup --python script.py`;
`/opt/xtools/blender_render.py` renders point clouds or meshes from an OpenCV camera. Python 3 with numpy, scipy,
opencv (cv2), pillow, matplotlib, scikit-image, scikit-learn, pandas, networkx, trimesh, open3d, torch, kornia,
numba, pycolmap, pyceres, gtsam, gsplat, nvdiffrast, lpips; the `colmap`, `ffmpeg` and ImageMagick command-line
tools; the CUDA compiler (`nvcc`, `ninja`, `CUDA_HOME`) for building CUDA extensions.
You can view images, including ones you generate. Commands can run in the background (`nohup ... > log 2>&1 &`).
There is no internet access: nothing can be downloaded and no packages can be installed.
Everything listed above is already in the container.

[...]

## Rules

- Do not try to obtain the ground truth for these photos, e.g. by searching for or downloading the
  benchmark dataset, its annotations, or published results on it.
- The session is killed after 60 minutes. Whatever valid `/work/pose.txt` is on disk then is scored.

Do your best to get the most accurate rotation you can.
````

</details>

## Citation

```bibtex
@article{cho2026agentic,
  title   = {Agentic Geometric Perception},
  author  = {Cho, Seokju and Song, Chan Hee and Badki, Abhishek and Su, Hang and Wen, Bowen and Hachiuma, Ryo and Lee, Byung-Kwan and Chen, Siyi and Blukis, Valts and Yang, Chiao-An and Liu, Sifei and Birchfield, Stan and Kautz, Jan and Kim, Seungryong and Wang, Yu-Chiang Frank and Chen, Min-Hung},
  journal = {arXiv preprint arXiv:2612.06322},
  year    = {2026}
}
```
