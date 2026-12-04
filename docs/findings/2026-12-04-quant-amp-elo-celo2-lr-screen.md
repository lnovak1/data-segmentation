# Learning-rate screen of Quant-Amp-ELO-Celo2 on fold 0 (2026-12-04)

This note is the record behind D57. It gives every screen run of the fifth arm (D54), its score, and how the
rule of D10 chose its learning rate. The rule is applied by code (`segstudy submit cv`); nothing here was chosen
by hand. The screens of the other arms are in other notes:

- `2026-11-10-lr-screen.md`: Celo2 and AdamW.
- `2026-11-15-elo-celo2-lr-screen.md`: ELO-Celo2.
- `2026-11-18-quant-elo-celo2-lr-screen.md`: Quant-ELO-Celo2.

## 1. What ran

| | |
|---|---|
| Code | `6779356` (`main`, the merge of the arm), clean tree (`git_dirty = false`), on the training PC (RTX 5070) |
| Configuration | one configuration hash for all six runs, `16d145ab…871b` |
| Manifest | `manifests/coco_person_v1.json`, SHA-256 `662d5ce8…bf1b`, the one every arm used |
| Data | Fold 0 of the pool: validation on fold 0, training on folds 1–4, seed 0. The 29 fold-0 screen runs of the five arms all have the same hashes for the lists of training images (`a6cbb8e6…`) and of validation images (`0cdfdf48…`). |
| One run | 12,500 steps at batch 8, validation every 1,250 steps, best of the 10 checkpoints (D11) |
| Recipe | ELO-Celo2's (D40), with the network whose second hidden layer is the amplitude-loading circuit run by PennyLane 0.45.1, and the weights of D56 (SHA-256 `bb0d80bb…55f2`) |
| Experiment | `coco-person`, parent run `screen/quant_amp_elo_celo2` (`0c7fe4f1`) |

All six runs finished all 12,500 steps with no non-finite loss.

- The five grid runs were queued on 2026-12-02 at 19:31 UTC.
- The extension was queued on 2026-12-03 at 21:43 UTC and finished on 2026-12-04 at 01:22 UTC.

The first run passed the pairing gate of the plan. Its step-1 training loss was 1.5014457702636719 and its
gradient norm 4.813657760620117, bit for bit the values of the 23 fold-0 runs of the other four arms.

## 2. Scores

The table gives the best-checkpoint validation micro Dice on fold 0, the step of that checkpoint and the MLflow
run. The other arms' scores are repeated from their notes for reading side by side.

| Learning rate | Quant-Amp-ELO-Celo2 | step | run | Quant-ELO-Celo2 | ELO-Celo2 | Celo2 | AdamW |
|---|---|---|---|---|---|---|---|
| 3e-6 (extension) | 0.8688 | 11,250 | `6c6edabe` | 0.8680 | 0.8694 | 0.8588 | not run |
| 1e-5 | **0.8732** | 12,500 | `ed1e2915` | **0.8722** | **0.8765** | **0.8679** | 0.8490 |
| 3e-5 | 0.8618 | 12,500 | `c168f5e8` | 0.8547 | 0.8675 | 0.8443 | 0.8673 |
| 1e-4 | 0.8298 | 12,500 | `dec3724e` | 0.8150 | 0.8358 | 0.8026 | **0.8715** |
| 3e-4 | 0.7787 | 12,500 | `5e35080b` | 0.7608 | 0.7794 | 0.7850 | 0.8566 |
| 1e-3 | 0.6295 | 12,500 | `5a8fcec8` | 0.6361 | 0.6642 | 0.7668 | 0.8172 |

## 3. Selection

**Quant-Amp-ELO-Celo2: 1e-5.**

- Its best rate was the lowest of the grid. D10 therefore required the next half-decade value below, 3e-6,
  before any selection; `segstudy submit cv` refused to queue the folds and named that extension.
- The 3e-6 run scored 0.8688, below 0.8732 at 1e-5. 1e-5 is now inside the tried range, the rule selects it,
  and no further extension is owed.
- The cross-validation parent `cv/quant_amp_elo_celo2` (`d288875d`) carries `lr_selected = 1e-05` and the note
  "best LR 1e-05 is inside the screened range".

As for the other three learned optimizers, the arm was screened at six rates and selected 1e-5.

## 4. What these numbers are not

They come from one fold and one seed, and each arm's rate was chosen on this fold's validation score, so the
fold-0 scores of the selected rates are optimistic (D10).

At its selected rate, on this fold's validation set, Quant-Amp-ELO-Celo2 is:

- 0.0033 below ELO-Celo2;
- 0.0010 above Quant-ELO-Celo2;
- 0.0053 above Celo2;
- 0.0017 above AdamW.

These differences select a learning rate and nothing else. The arm's planned comparison is the one fixed in D55:
against ELO-Celo2, on the test set, paired over the five folds.

## 5. Observations, not results

These observations come from one fold and one seed per rate, so the size of the run-to-run variation is not
known here.

- Quant-Amp-ELO-Celo2 is below ELO-Celo2 at every rate: by 0.0006 at 3e-6, 0.0033 at 1e-5 and 0.0007 at 3e-4,
  and by 0.0057 to 0.0347 at the other three.
- It is above Quant-ELO-Celo2 at five of the six rates (by 0.0008 to 0.0179) and below it at 1e-3 (by
  0.0066).
- Its curve over the rates has the shape of ELO-Celo2's: the same best rate, and the same steep loss at high
  rates, where the 1-D parameters move at 20 × the rate (D40).
- At 1e-5 its best checkpoint is the last one. The last three validations scored 0.8719, 0.8724 and 0.8732.
- The median of the gradient's global norm over the first 1,250 steps of the 1e-5 run was 3.5, as in
  ELO-Celo2's and Quant-ELO-Celo2's runs. The clip at 1.0 therefore rescaled the steps here too.

## 6. Cost

- **Time per run:** each run took about 3 h 38 min from its start to its last heartbeat, validation and
  checkpoints included.
- **Total:** the six runs took about 21.9 GPU-hours. The five grid runs ran one after another, from 19:31 UTC on
  2026-12-02 to 13:46 UTC on 2026-12-03.
- **Training step:** the median training step of the 1e-5 run was 993 ms. At the same rate, ELO-Celo2's run took
  794 ms and Quant-ELO-Celo2's 977 ms.
- **Update cost of the circuit:** the step is 199 ms slower than ELO-Celo2's. This is close to the 186 ms by
  which the update alone was slower in the benchmark of 2026-12-02 (220.9 against 35.0 ms;
  `2026-12-02-quant-amp-elo-celo2-cost.md`).
- **Memory:** the full training step fits in the 12 GB of the GPU.
- **Cross-validation:** the four runs (folds 1 to 4) were queued on 2026-12-04 at about 11:13 UTC. At this pace
  they need about 14.5 hours.
