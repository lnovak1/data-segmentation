# Learning-rate screen of ELO-Celo2 on fold 0 (2026-11-15)

The record behind D41: every screen run of the added arm (D39), its score, and how the rule of D10 chose its
learning rate. The rule is applied by code (`segstudy submit cv`); nothing here was chosen by hand. The screen
of the two primary arms is in `2026-11-10-lr-screen.md`.

## 1. What ran

| | |
|---|---|
| Code | the grid from `2bf25ea`, the extension from `4283baf` (the merge of `2bf25ea` into `main`: the same tree for the arm); clean trees, on the training PC (RTX 5070) |
| Configuration | one configuration hash for all six runs, `7fa5592d…` |
| Manifest | `manifests/coco_person_v1.json`, SHA-256 `662d5ce8…bf1b`, the one the primary arms used |
| Data | fold 0 of the pool: validation on fold 0, training on folds 1–4; seed 0 |
| One run | 12,500 steps at batch 8, validation every 1,250 steps, best of the 10 checkpoints (D11) |
| Recipe | D40: ELO-Celo2's weights, global-norm clip 1.0, bias-corrected features, 1-D parameters at 20 × the rate |
| Experiment | `coco-person`, parent run `screen/elo_celo2` (`e02646e7`) |

All six runs finished all 12,500 steps with no non-finite loss.

The five grid runs were first queued on 2026-11-14 and refused at once by the worker, whose own code
(`main` on the PC) did not know the arm yet. Nothing had trained. After the arm was merged into `main` and the
server restarted, the same five runs were put back with `segstudy resume`; the refusal is kept in their tag
`error_before_resume`.

## 2. Scores

Best-checkpoint validation micro Dice on fold 0, with the step of that checkpoint and the MLflow run. The two
primary arms' scores are repeated from `2026-11-10-lr-screen.md` for reading side by side.

| Learning rate | ELO-Celo2 | step | run | Celo2 | AdamW |
|---|---|---|---|---|---|
| 3e-6 (extension) | 0.8694 | 11,250 | `67d11313` | 0.8588 | not run |
| 1e-5 | **0.8765** | 11,250 | `e6b3ca3c` | **0.8679** | 0.8490 |
| 3e-5 | 0.8675 | 12,500 | `5a3b9a69` | 0.8443 | 0.8673 |
| 1e-4 | 0.8358 | 12,500 | `cd10b1d6` | 0.8026 | **0.8715** |
| 3e-4 | 0.7794 | 12,500 | `b650c96c` | 0.7850 | 0.8566 |
| 1e-3 | 0.6642 | 12,500 | `12b9b69d` | 0.7668 | 0.8172 |

## 3. Selection

**ELO-Celo2: 1e-5.** Its best rate was the lowest of the grid, so D10 required the next half-decade value
below, 3e-6, before any selection. That run scored 0.8694, below 1e-5's 0.8765. 1e-5 is now inside the tried
range and the rule selects it. No further extension is owed. The cross-validation parent `cv/elo_celo2`
(`589a668b`) carries `lr_selected = 1e-05` and the note "best LR 1e-05 is inside the screened range".

ELO-Celo2 was screened at six rates, as Celo2 was, and for the same reason.

## 4. What these numbers are not

They come from one fold and one seed, and each arm's rate was chosen on this fold's validation score, so the
fold-0 scores of the selected rates are optimistic (D10). At its selected rate ELO-Celo2 is 0.0086 above Celo2
and 0.0050 above AdamW on this fold's validation set. That selects a learning rate and nothing else: the
comparison between the optimizers is the paired 5-fold cross-validation and the test evaluation (D12, D39).

## 5. Observations, not results

- ELO-Celo2 and Celo2 select the same rate, 1e-5. It is below every rate their papers select for training
  from scratch (2e-5 to 4.6e-4 for Celo2; 3.16e-5 and 3.16e-4 in the ELO-Celo2 commands).
- ELO-Celo2 loses more than Celo2 at the high rates (0.6642 against 0.7668 at 1e-3). Its 1-D parameters move at
  20 × the rate (D40), so at 1e-3 the BatchNorm scales and shifts move at 2e-2.
- The gradient's global norm was between 3 and 5 during the first 1,250 steps of the 1e-5 run, so the clip at
  1.0 rescaled every step.

## 6. Cost

One run took about 3 h 03 min to 3 h 05 min from the job's start to its last heartbeat, validation and
checkpoints included; the six runs took about 18.4 GPU-hours. The median training step of the 1e-5 run over its
first 1,250 steps was 794 ms, against 777 ms for Celo2's run at the same rate.
