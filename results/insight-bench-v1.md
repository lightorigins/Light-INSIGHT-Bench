# INSIGHT-Bench v1 (archived)

This is the record of the first INSIGHT-Bench split, as it was published with
[LightNav-0](https://github.com/lightorigins/LightNav-0) in September 2026. The current version is v2 — see the
[README](../README.md) and [What changed in v2](../README.md#what-changed-in-v2). v1 stays runnable, unchanged, so a number
measured on it can still be checked against the number it was published beside.

| | |
| :--- | :--- |
| Coordinate | `insight-bench-v1@1.0.0` |
| Episode file | `insight_bench/v1/episodes.jsonl` in the Hugging Face dataset [`LightOriginsHQ/Light-INSIGHT-Bench`](https://huggingface.co/datasets/LightOriginsHQ/Light-INSIGHT-Bench) |
| Episode file sha256 | `a1828911ce642521d4bdd38b6c23a4a7a9f2623cbced8688f88a578a6a3c55af` |
| Episodes / scenes | 1,097 / 210 |
| Leaderboard data | [`docs/data/leaderboard-v1.json`](../docs/data/leaderboard-v1.json), built from [`submissions/v1/`](../submissions/v1/) |

Every `scripts/eval_*.sh` runs it when `SUITE` names it; the episode file is then read from
`$DATA_DIR/insight_bench/v1/episodes.jsonl`:

```bash
SUITE=insight-bench-v1@1.0.0 MODEL_PATH=<path/to/LightNav-0>/checkpoints/LightNav-0 \
MODEL_PYTHON=<path/to/LightNav-0>/.venv/bin/python bash scripts/eval_lightnav0.sh
```

## Composition

| Scene type | Scenes | Episodes | Base | Direction | Relation | Extremum | Ordinal |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apartment | 120 | 239 | 50 | 50 | 50 | 50 | 39 |
| House | 61 | 216 | 50 | 50 | 31 | 50 | 35 |
| Commercial | 10 | 195 | 42 | 40 | 30 | 50 | 33 |
| Institution | 11 | 219 | 50 | 49 | 32 | 50 | 38 |
| Outdoor | 8 | 228 | 45 | 50 | 50 | 50 | 33 |
| **Total** | **210** | **1,097** | **237** | **239** | **193** | **250** | **178** |

## Protocol

The same deployment protocol v2 uses; nothing in it changed between versions.

| | |
| :--- | :--- |
| Observation | forward-facing monocular RGB, 480x270 — no depth, no odometry, no panorama |
| Field of view | 120° horizontal |
| Camera height | 1.0 m |
| Action budget | 300 actions per episode |
| Success radius | 2.0 m indoor, 3.0 m outdoor |
| Success condition | stop inside the radius **and** the target lies inside the 120° field of view of the final frame |
| Metrics | SR, SPL, terminal NE — printed as `success-rate`, `spl` and `distance_to_goal` |

**NE is `metrics.distance_to_goal` in the run result** — the straight line from where the agent stopped to the target.
A trace carries a different, route-following distance under `route_distance_remaining_m`; do not read that one as NE.

## Published results

Fine-grained success rate: the first five columns group episodes by instruction type, the next five by scene type. **Bold**
and <u>underlined</u> denote best and second best.

<div align="center">
<img src="../assets/insight_radar.png" alt="Success rate by instruction type and by scene type, LightNav-0 against six open-source policies" width="95%"/>
</div>

**Success rate by instruction type and by scene type**, on a shared 0-70 scale. LightNav-0 is the thick blue outline; the
six baselines are thin. The numbers are the table below.

| Method | Base | Direction | Relation | Extremum | Ordinal | Apartment | House | Commercial | Institution | Outdoor | Avg. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JanusVLN | 32.5 | 28.5 | <u>28.5</u> | 22.0 | <u>25.8</u> | <u>39.7</u> | 35.2 | <u>26.7</u> | <u>18.3</u> | <u>16.7</u> | <u>27.4</u> |
| NaVid | <u>37.6</u> | <u>29.7</u> | 18.7 | <u>22.4</u> | 24.2 | 37.7 | <u>39.8</u> | 24.6 | <u>18.3</u> | 13.6 | 26.9 |
| Uni-NaVid | 32.9 | 29.3 | 21.8 | 16.8 | 19.7 | 39.3 | 28.7 | 23.1 | 15.5 | 14.0 | 24.3 |
| TAMP-Nav | 18.1 | 14.2 | 17.6 | 10.8 | 20.8 | 26.8 | 18.5 | 15.9 | 9.6 | 8.3 | 16.0 |
| InternVLA-N1 | 18.1 | 13.0 | 9.8 | 8.4 | 7.9 | 12.1 | 19.0 | 12.3 | 7.8 | 7.5 | 11.7 |
| StreamVLN | 15.6 | 9.6 | 14.5 | 8.0 | 10.7 | 19.7 | 15.7 | 12.8 | 4.1 | 5.3 | 11.6 |
| **LightNav-0** | **45.1** | **57.7** | **37.8** | **37.2** | **38.2** | **61.1** | **50.5** | **42.1** | **29.2** | **34.2** | **43.7** |

<div align="center">
<img src="../assets/insight_bench_matrix.png" alt="Joint scene-instruction capability matrix of LightNav-0, per-cell success rate over evaluated episodes" width="85%"/>
</div>

**Joint scene–instruction capability matrix of LightNav-0 on the INSIGHT-Bench evaluation split.** The caption below is the published figure's own, describing the published measurement. Your own matrix will put its best cell elsewhere. Each cell reports SR and
successful episodes over evaluated episodes. Warm cells fall below the overall SR of 43.66%, cool cells exceed it;
saturation encodes the magnitude of that deviation on the colorbar scale, and thin borders mark row, column and overall
totals. The bottom-right cell is the aggregate result (479/1,097); the best and worst intersections are House–Direction
(74.0%, 37/50) and Institution–Extremum (18.0%, 9/50).

## What this repository measured for the same model

The table under [Published results](#published-results) is the published measurement. The row below is what this repository measured, running the released
LightNav-0 checkpoint over all 1,097 episodes of the pinned episode file on one L20, with the commands in the [README](../README.md):

| | Base | Direction | Relation | Extremum | Ordinal | Apartment | House | Commercial | Institution | Outdoor | Avg. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| published | 45.1 | 57.7 | 37.8 | 37.2 | 38.2 | 61.1 | 50.5 | 42.1 | 29.2 | 34.2 | 43.7 |
| this repository | 50.2 | 55.6 | 41.7 | 34.4 | 42.1 | 65.7 | 51.9 | 39.0 | 31.7 | 34.6 | 44.9 |

SPL 0.431, NE 3.91 m, mean stop step 57.3, on episodes whose digest matches the pin.

**Expect your own numbers to move.** The policy samples, so no two runs agree episode for episode.
