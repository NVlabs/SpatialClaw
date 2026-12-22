# SpatialClaw beyond the paper's 20 benchmarks

Beyond the 20 benchmarks of the paper, this page lists 16 further spatial-reasoning benchmarks on which SpatialClaw scores higher than a **no-tool chain-of-thought baseline of the same model on the same items**.

**Setup.** Backbone Qwen3.6-27B (vLLM, thinking on) for both arms. Agent = the SpatialClaw harness of this branch (code cells, Reconstruct, SAM3, `vlm.*` sub-queries). Baseline = `spatial_agent/entrypoints/cot_baseline.py` (chain of thought, no tools). The harness of this branch differs from the paper release on `main`, so these figures are not comparable with the paper's tables; to reproduce the paper's tables, use `main`. Each row uses the full benchmark or a fixed subset of its items (a pinned `_c<N>` / `_s<N>` config; for Point-Bench the items named in its row); dataset sources, configs and the expected `data/` layout are listed in [configuration.md](configuration.md#benchmarks-beyond-the-paper).

## Results

Δ = SpatialClaw − CoT in points, computed before rounding.

| Benchmark | Venue | Input; answer | No-tool CoT | SpatialClaw | Δ |
|---|---|---|---:|---:|---:|
| [CrossPoint-Bench](https://arxiv.org/abs/2512.04686) | arXiv 2025 | 1–2 images; points + MCQ | 43.7 | 75.7 | +32.0 |
| [OST-Bench](https://arxiv.org/abs/2507.07984) | NeurIPS 2025 | up to 32 images over turns; option text or number | 62.8 | 77.8 | +15.1 |
| [Ego3D-Bench](https://arxiv.org/abs/2509.06266) | ICLR 2026 | 5–7 camera views; MCQ + numeric | 71.2 | 83.9 | +12.7 |
| [SpatialRGPT-Bench](https://arxiv.org/abs/2406.01584)¹ | NeurIPS 2024 | 1 image + regions; yes/no, numeric | 53.8 | 63.7 | +9.9 |
| [SAW-Bench](https://arxiv.org/abs/2602.16682) | ICML 2026 | video, up to 32 frames; MCQ | 49.3 | 57.8 | +8.5 |
| [ReVSI (32-frame)](https://arxiv.org/abs/2604.24300) | ICML 2026 | video, 32 frames; numeric + MCQ | 58.8 | 66.0 | +7.1 |
| [BEAR](https://arxiv.org/abs/2510.08759) | ICML 2026 | image and/or video; MCQ, point or box | 63.8 | 67.2 | +3.4 |
| [Where2Place](https://arxiv.org/abs/2406.10721) | CoRL 2024 | 1 image; points | 62.3 | 65.6 | +3.3 |
| [MultihopSpatial](https://arxiv.org/abs/2603.18892) | ECCV 2026 | 1 image; MCQ | 62.4 | 65.5 | +3.1 |
| [CountQA](https://arxiv.org/abs/2508.06585) | ICCV 2025 Workshop | 1 image; count | 54.0 | 56.9 | +2.9 |
| [Point-Bench (short edge ≥ 480 px)](https://arxiv.org/abs/2505.09990) | arXiv 2025 | 1 image; points | 73.1 | 75.6 | +2.6 |
| [MV-RoboBench](https://arxiv.org/abs/2510.19400) | ICLR 2026 | 3–6 images; MCQ | 57.0 | 59.1 | +2.2 |
| [PixMo-Count](https://arxiv.org/abs/2409.17146) | CVPR 2025 | 1 image; count | 85.6 | 87.4 | +1.8 |
| [EgoProx](https://arxiv.org/abs/2605.24456) | CVPR 2026 | 8 video frames; MCQ | 45.6 | 47.4 | +1.8 |
| [Spatial-IQ](https://arxiv.org/abs/2607.22864) | NeurIPS 2026 | 1 image; integer | 46.2 | 47.5 | +1.3 |
| [EmbSpatial-Bench](https://arxiv.org/abs/2406.05756) | ACL 2024 | 1 image; MCQ | 85.1 | 85.7 | +0.6 |

¹ SpatialRGPT-Bench is scored with a deterministic re-implementation of the official GPT-4-turbo judge (same numeric tolerance and qualitative buckets), not the judge itself; its results carry `"scoring": "deterministic_proxy (non-official; the official metric uses a GPT-4-turbo judge)"`.
