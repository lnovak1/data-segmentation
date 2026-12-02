# Celo2 vs AdamW: a reproducible segmentation study

Does the learned optimizer **Celo2** (Moudgil, Knyazev & Belilovsky, ICLR 2026) train a segmentation network
better or worse than **AdamW**, everything else held fixed? This repository answers it on COCO 2017 person
segmentation with a ResNet18-UNet in JAX, using held-out test data, 5-fold grouped cross-validation, a
protocol frozen before training, and MLflow as the record of every result.

- **Protocol** (data separation, stages, test lock, statistics): [`docs/protocol.md`](docs/protocol.md)
- **Every decision and why** (and where it goes in the article): [`docs/decisions.md`](docs/decisions.md)
- **The training PC** (Windows + WSL2 + RTX 5070): [`docs/setup_pc.md`](docs/setup_pc.md)

## Repository map

```
configs/coco_person.cfg     the study's settings (strict; machine paths come from SEGSTUDY_* variables)
manifests/                  the committed split: test ids, pool, groups, folds, image hashes
src/segstudy/
  config.py                 config parsing, run identity, machine paths
  data/                     COCO person masks, similarity, manifest + guards, audit, cache, loaders
  model.py, weights.py      Flax ResNet18-UNet; pinned weight download with hash checks
  optim/                    celo2.py, adamw.py, elo_celo2.py, quant_elo_celo2.py and quant_amp_elo_celo2.py
                            (one module per optimizer), schedule.py, data/ (the meta-trained weights of the
                            two quantum-layer arms)
  losses.py, metrics.py     Dice + BCE and pixel metrics over non-ignored pixels
  train.py, stages.py       one fold run; LR rule, test lock, test evaluation
  tracking.py               every MLflow call
  queue.py, jobs.py, worker.py   the job queue, the per-stage runner, the server's worker
  stats.py, report.py       paired statistics; the article's tables and figures
  cli.py                    the `segstudy` command
src/quantlo/                the quantum layer and its network, shared with the meta-training environment
src/quantamp/               the amplitude-loading layer, executed by PennyLane, and its network (fifth arm)
metatrain/                  meta-training of Quant-ELO-Celo2 with the ELO authors' code (own environment)
experiments/quant_amp/      meta-training of Quant-Amp-ELO-Celo2 (own environment), its record and its result
server/                     the training server: Windows launcher and WSL start/stop scripts
teaching/                   standalone single-file AdamW and Celo2 for class (only JAX needed)
tests/                      unit/, integration/ (incl. an end-to-end study), parity/, teaching/
tools/                      the smp 0.6.0 reference export for the parity test; the circuit figure
docs/                       protocol, decisions, PC setup, dated findings
reports/                    the article's tables and figures (from `segstudy report`)
```

## Quick start (development, on the Mac)

```bash
uv sync
```

```bash
uv run pytest -m "not gpu and not parity"
```

```bash
uv run pre-commit install
```

CI runs ruff, ruff format, mypy and the test suite (with an 80% coverage floor) on every push, and lints the
server scripts. The GPU and parity tests run on the training PC (`docs/setup_pc.md`, step 4).

## The training server

The PC runs MLflow and a worker that executes queued jobs one at a time, each from a clean checkout of a pushed
commit. You submit jobs from the Mac and watch them in the MLflow UI. Setup: [`docs/setup_pc.md`](docs/setup_pc.md).

## Reproduce the article

Point the CLI at the server by its full Tailscale name (`docs/setup_pc.md` §7), then run the stages in order.
Each `submit` refuses uncommitted or unpushed code; `segstudy status` shows progress and errors.

```bash
export SEGSTUDY_TRACKING_URI=http://<training-pc>.<tailnet>.ts.net:5000
```

1. **Manifest and audit.** `uv run segstudy submit manifest`. When it finishes, review the audit page and
   thresholds (`docs/protocol.md` §2), then `uv run segstudy fetch-manifest <run-id>`.
2. **Freeze.** Commit the manifest, the audit summary in `docs/findings/` and any decision updates, then tag and
   push: `git tag -a protocol-v1 -m "protocol freeze"` and `git push origin main protocol-v1`.
3. **Prepare and bench.** `uv run segstudy submit prepare`, then `uv run segstudy submit bench`.
4. **Screen.** `uv run segstudy submit screen`. If `submit cv` says an extension is owed, run
   `uv run segstudy submit screen --extend <arm>` and wait for it.
5. **Cross-validation.** `uv run segstudy submit cv`. Record the selected LRs as D24 and D25.
6. **Test.** `uv run segstudy submit test` (after all folds finish).
7. **Report.** `uv run segstudy report` writes `reports/coco_person/`. Commit it.

## Data and licences

COCO 2017 annotations are CC BY 4.0; images remain under their Flickr terms. The repository commits only image
ids and hashes; the images stay on the training PC. Cite Lin et al., *Microsoft COCO: Common Objects in
Context*, ECCV 2014, and the Celo2 paper (arXiv 2602.19142).
