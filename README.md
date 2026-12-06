# Learned optimizers against AdamW: a reproducible segmentation study

Does a learned optimizer train a segmentation network better or worse than **AdamW**, everything else held
fixed? This repository answers it for **Celo2** (Moudgil, Knyazev & Belilovsky, ICLR 2026), **ELO-Celo2**
(Huang *et al.*, 2026) and two variants of ELO-Celo2 of our own with a simulated quantum layer in their update
network, on COCO 2017 person segmentation with a ResNet18-UNet in JAX. It uses a held-out test set scored once
per optimizer, 5-fold grouped cross-validation, a protocol frozen before training, and MLflow as the record of
every result.

- **Protocol** (data separation, stages, test lock, statistics): [`docs/protocol.md`](docs/protocol.md)
- **Every decision and why** (and where it goes in the article): [`docs/decisions.md`](docs/decisions.md)
- **The articles:** [`paper/`](paper/README.md) (full, 15 pages, first four optimizers) and
  [`paper_6p/`](paper_6p/README.md) (six-page IEEE version, all five)
- **The training PC** (Windows + WSL2 + RTX 5070): [`docs/setup_pc.md`](docs/setup_pc.md)

## Results

Test micro Dice on the 5,000 images of COCO `val2017`, mean ± SD of the five fold models, and the paired
difference over the five folds with its 95% t-interval ([`reports/coco_person/`](reports/coco_person/)).

| Optimizer | Learning rate | Test micro Dice | Planned comparison | Difference [95% interval] |
|---|---|---|---|---|
| AdamW | 1e-4 | 0.8648 ± 0.0022 | | |
| Celo2 | 1e-5 | 0.8616 ± 0.0019 | Celo2 − AdamW (fixed before any training) | −0.0032 [−0.0058, −0.0005] |
| ELO-Celo2 | 1e-5 | 0.8711 ± 0.0010 | added after the first result | +0.0063 [+0.0034, +0.0092] against AdamW |
| Quant-ELO-Celo2 | 1e-5 | 0.8668 ± 0.0025 | − ELO-Celo2 (fixed before its runs) | −0.0044 [−0.0071, −0.0016] |
| Quant-Amp-ELO-Celo2 | 1e-5 | 0.8671 ± 0.0024 | − ELO-Celo2 (fixed before its runs) | −0.0040 [−0.0064, −0.0017] |

A "gain" means an interval entirely above zero. The two quantum-layer variants, each meta-trained once by us,
gave no gain over the published ELO-Celo2 weights. The meta-trained weights of both quantum-layer networks are
in [`src/segstudy/optim/data/`](src/segstudy/optim/data/); their meta-training is in [`metatrain/`](metatrain/)
and [`experiments/quant_amp/`](experiments/quant_amp/). Their full meta-training records (checkpoints, logs,
evaluation runs) are on Hugging Face, under CC BY 4.0:
[lnovak1/quant-elo-celo2](https://huggingface.co/lnovak1/quant-elo-celo2) and
[lnovak1/quant-amp-elo-celo2](https://huggingface.co/lnovak1/quant-amp-elo-celo2).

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
tools/                      the smp 0.6.0 reference export for the parity test; the circuit figure; the Hugging Face upload folders
docs/                       protocol, decisions, PC setup, dated findings, research notes, Hugging Face model cards
reports/                    the study's tables and figures (from `segstudy report`)
paper/                      the full article, its tables and figures, and the check of every number in it
paper_6p/                   the six-page IEEE version, built from paper/ and the report, with its own check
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

The repository is licensed under **CC BY 4.0** ([`LICENSE`](LICENSE)): it may be used, shared and adapted for
any purpose, commercial included, with credit to the author (Leonardo Novak) and a link to this repository. The
parts taken from Celo2, ELO and segmentation_models.pytorch keep their own licences
([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

COCO 2017 annotations are CC BY 4.0; images remain under their Flickr terms. The repository commits only image
ids and hashes; the images stay on the training PC. Cite Lin et al., *Microsoft COCO: Common Objects in
Context*, ECCV 2014, the Celo2 paper (arXiv 2602.19142) and the ELO paper (arXiv 2607.06772).
