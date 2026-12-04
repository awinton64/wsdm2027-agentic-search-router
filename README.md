# Winton Labs: step-aware experience router

Team **Winton Labs** entry for the [WSDM Cup 2027 Agentic Search over Instruction Trajectories](https://wsdm2027-cup.github.io/agenticsearch/) challenge. This README is also the `README.md` inside the submitted `submission.zip`.

## Submission facts

| Item | Value |
| --- | --- |
| Image tag | `winton-labs-router:r2` |
| Platform | `linux/amd64`, CPU only, offline at runtime |
| Method path | `algorithms/methods/router.py` |
| Own code | `algorithms/methods/router.py`, `algorithms/wl_router/` |
| Organizer files | `algorithms/__init__.py`, `base.py`, `protocol.py`, `service.py`, `baselines/`, `methods/__init__.py`, `methods/example.py`, `docker/requirements.algorithm.txt`, `.dockerignore`: unmodified, from the official starter kit at commit `37ed2830b593f7d089846997cade8a792cfa7cf2`. `docker/Dockerfile.algorithm`: the same template with one edit to its weight-download instruction (see below); every container setting is unchanged |
| Extra Python dependencies | none beyond the template's `docker/requirements.algorithm.txt` |
| Extra models | none used by the method. The unmodified template `Dockerfile.algorithm` still bakes in `BAAI/bge-small-en-v1.5` (revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`) for the official dense baseline; the router never loads it |
| Extra data | none. No trajectory corpora, task-answer databases or development tasks are in the image. All indexes are built in memory in `prepare()` from the official public trajectory corpus passed at run time |

Exact build command, run from the unzipped package directory (the directory that holds `algorithms/`, `docker/` and `.dockerignore`):

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.algorithm -t winton-labs-router:r2 .
```

Run it with the official launcher from the starter kit:

```bash
python3 docker/launch.py run --dataset all --algorithm-image winton-labs-router:r2 --method algorithms/methods/router.py
```

## Method

The router turns the public trajectory library and the current episode's own history into short, executable guidance before every model call.

- **ALFWorld.** Each call rebuilds the task state from the episode history: current location, receptacles visited, opened and closed, objects seen and where, what the agent holds, whether it has been heated, cooled or cleaned, how many objects have been delivered, and where a lamp is. The goal type, object and target are parsed from the goal text (with a corpus-vocabulary fallback for unseen phrasings). The guidance then gives:
  - an object-agnostic plan: the most common action skeleton of the five nearest same-type corpus trajectories (BM25 over goals), with historical object names removed and the current names filled in;
  - a location prior P(receptacle type | object type) learned from every corpus observation and `take X from Y` step, used to rank unchecked places; sightings from earlier tasks in the same run are added at the next reset (state across hidden tasks is allowed by the FAQ; kept in memory only);
  - step-level retrieval (BM25 over abstracted state tokens of all corpus steps), shown only as corroboration because the public trajectories skip steps;
  - a suggested next action built from the tracked state and labelled an exact command only when its normalized form (case and spacing) matches an entry of `available_actions`, plus alarms for rejected actions, repeats, cycles and a low remaining budget.
- **HotpotQA.** A finish enforcer: every call states that the answer must be submitted with the `hotpotqa_step` tool as `finish[<short answer>]`, because a plain-text answer scores 0. It adds short-span answer style, yes/no detection, options extracted from "A or B" comparison questions, bridge-entity advice and a bridge check, two compact solved examples of the same question type (question-level BM25), stage statistics from the corpus (how often solved runs submitted at this stage), a nudge to finish after enough reading, and duplicate-search alarms.
- **WebShop.** The official BM25 baseline, unchanged.
- **Safety.** Any exception inside the router falls back to the BM25 baseline's guidance for that call, so an unexpected input format degrades to the baseline instead of failing the task.
- **Rules.** The current task's `task_id` is never read. Public corpus `task_id` values (unchanged per the FAQ) are used only to label corpus rows by task type when the indexes are built. `retrieved_ids` lists the corpus `task_id` of every specific trajectory behind something the guidance shows, and nothing else: in ALFWorld, the five trajectories whose skeletons vote on the plan and, when the step vote is shown, every trajectory behind the (up to 15) similar states it counts; in HotpotQA, the solved examples shown and, when the question type is decided by retrieval, every corpus row (up to 15) whose type label voted. Corpus-wide statistics (the location prior, HotpotQA stage statistics and the parsing vocabulary) aggregate all rows rather than selecting specific trajectories, so they are not listed. `tests/test_retrieved_ids.py` checks this against an independent re-derivation. Runtime caches would go to `/tmp` or `/cache`; the method writes none.

Prepare takes about 0.1 s and each guidance call about 4 ms on one CPU core.

## Local evaluation (development tasks)

Paired comparison on a fixed stratified subset of the public development tasks (15 ALFWorld covering all six task types, 15 HotpotQA with 10 bridge and 5 comparison questions), same tasks and model for both methods. Model: local Qwen3.5-9B (Ollama, q4_K_M quantization, thinking off, temperature 0, 32k context), 50 actions and 50 model calls per task, 900 s local episode timeout because local inference is slower than an API. These are small-sample, local-model numbers, not an estimate of the official score. They were measured with the `submission-r1` code; `submission-r2` changes only the `retrieved_ids` field (the guidance text was byte-identical on 2,328 replayed calls).

| Domain | BM25 baseline | Router | Router better / worse / tied |
| --- | --- | --- | --- |
| ALFWorld | 7/15 | 15/15 | 8 / 0 / 7 |
| HotpotQA | 4/15 | 5/15 | 3 / 2 / 10 |
| WebShop | not evaluated locally | same as BM25 | n/a |

Mean actions per ALFWorld task fell from 21.3 (BM25) to 7.0 (router). With the router, HotpotQA episodes never ended with a plain-text answer (BM25: 3 of 15).

## Dockerfile edit

The template's weight-download instruction lets `huggingface_hub` leave build records in the image: an `hf_xet` download log with session and request identifiers and build-host memory figures, and a downloaded agent catalog (`.agent_harnesses.json`). Our `docker/Dockerfile.algorithm` makes one change to that instruction: it sets `HF_HUB_DISABLE_TELEMETRY=1` for the download command and deletes `/opt/models/huggingface/xet` and `.agent_harnesses.json` in the same `RUN`, so those bytes never reach a saved layer. The base image, `ENV`, `WORKDIR`, `USER`, `CMD` and the downloaded weights are unchanged. The exact edit is in `tools/dockerfile_edit.py`.

## Data sources

Only the official public trajectory corpus supplied by the organizers at run time. No offline training, no self-generated trajectories and no external data are used.

## Building submission.zip from this repository

```bash
tools/build_submission.sh      # needs Docker with linux/amd64 support, curl, zip, python3
```

The script downloads the organizer files at the pinned commit and checks them against `tools/starter-kit.lock`, applies the Dockerfile edit, assembles the five items, builds the image, runs `tests/` inside it, saves it and scans every layer for build records (`tools/scan_image.py`), writes `submission.zip` and `submission.zip.sha256` under `build/`, and runs `tools/check_submission.py` (layout, organizer file hashes, the single Dockerfile edit, image platform and settings, and that `/app/algorithms` inside the image equals the zipped `algorithms/`).

## License and attribution

- The code in this repository (`algorithms/methods/router.py`, `algorithms/wl_router/`, `tests/`, `tools/`) is released under the MIT License (see `LICENSE`).
- The starter-kit files listed above belong to the WSDM Cup 2027 organizers (openJiuwen team). Their repository carries no license, so they are not included in this repository and are not covered by the MIT License (nor is the edited `Dockerfile.algorithm` in `submission.zip`); `tools/fetch_starter_kit.sh` downloads them unmodified from https://github.com/wsdm2027-cup/wsdm2027-cup.github.io.
- ALFWorld, WebShop and HotpotQA are the benchmark environments used by the challenge; see the starter kit's `licenses/` for their terms. This repository contains none of their data.
- Built by Andrew Winton with AI coding assistance (Claude).
