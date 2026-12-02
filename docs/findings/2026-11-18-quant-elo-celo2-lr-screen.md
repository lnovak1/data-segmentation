# Learning-rate screen of Quant-ELO-Celo2 on fold 0 (2026-11-18)

The record behind D46: every screen run of the second added arm (D43), its score, and how the rule of D10
chose its learning rate. The rule is applied by code (`segstudy submit cv`); nothing here was chosen by hand.
The screens of the other arms are in `2026-11-10-lr-screen.md` (Celo2, AdamW) and
`2026-11-15-elo-celo2-lr-screen.md` (ELO-Celo2).

## 1. What ran

| | |
|---|---|
| Code | `a59f7c7` (`main`, the merge of the arm), clean tree, on the training PC (RTX 5070) |
| Configuration | one configuration hash for all six runs, `c415cced…` |
| Manifest | `manifests/coco_person_v1.json`, SHA-256 `662d5ce8…bf1b`, the one every arm used |
| Data | fold 0 of the pool: validation on fold 0, training on folds 1–4; seed 0. The lists of training and validation images have the hashes of the other arms' fold-0 runs |
| One run | 12,500 steps at batch 8, validation every 1,250 steps, best of the 10 checkpoints (D11) |
| Recipe | ELO-Celo2's (D40), with the network that has the quantum layer and the weights of D45 (SHA-256 `5df17eb2…28d6`) |
| Experiment | `coco-person`, parent run `screen/quant_elo_celo2` (`a5af00c2`) |

All six runs finished all 12,500 steps with no non-finite loss. The five grid runs were queued on 2026-11-17
at 20:37 and the extension on 2026-11-18 at 15:21 (local time).

## 2. Scores

Best-checkpoint validation micro Dice on fold 0, with the step of that checkpoint and the MLflow run. The
other arms' scores are repeated from their notes for reading side by side.

| Learning rate | Quant-ELO-Celo2 | step | run | ELO-Celo2 | Celo2 | AdamW |
|---|---|---|---|---|---|---|
| 3e-6 (extension) | 0.8680 | 11,250 | `f450ae5f` | 0.8694 | 0.8588 | not run |
| 1e-5 | **0.8722** | 12,500 | `d1e4a1fb` | **0.8765** | **0.8679** | 0.8490 |
| 3e-5 | 0.8547 | 12,500 | `f5b6f1e7` | 0.8675 | 0.8443 | 0.8673 |
| 1e-4 | 0.8150 | 12,500 | `f4590afd` | 0.8358 | 0.8026 | **0.8715** |
| 3e-4 | 0.7608 | 11,250 | `bdd56ff9` | 0.7794 | 0.7850 | 0.8566 |
| 1e-3 | 0.6361 | 12,500 | `6ceafcc9` | 0.6642 | 0.7668 | 0.8172 |

## 3. Selection

**Quant-ELO-Celo2: 1e-5.** Its best rate was the lowest of the grid, so D10 required the next half-decade
value below, 3e-6, before any selection. That run scored 0.8680, below 1e-5's 0.8722. 1e-5 is now inside the
tried range and the rule selects it. No further extension is owed. The cross-validation parent
`cv/quant_elo_celo2` (`796df763`) carries `lr_selected = 1e-05` and the note "best LR 1e-05 is inside the
screened range".

The arm was screened at six rates, as Celo2 and ELO-Celo2 were, and for the same reason. The three learned
optimizers select the same rate.

## 4. What these numbers are not

They come from one fold and one seed, and each arm's rate was chosen on this fold's validation score, so the
fold-0 scores of the selected rates are optimistic (D10). At its selected rate Quant-ELO-Celo2 is 0.0043 below
ELO-Celo2, 0.0043 above Celo2 and 0.0007 above AdamW on this fold's validation set. That selects a learning
rate and nothing else: the arm's comparison is the one fixed in D44, on the test set, paired over the five
folds.

## 5. Observations, not results

- Quant-ELO-Celo2 is below ELO-Celo2 at each of the six rates, by 0.0014 at 3e-6, 0.0043 at 1e-5, and by
  0.013 to 0.028 at the four higher rates. One fold and one seed per rate: the size of the run-to-run
  variation is not known here.
- Its curve over the rates has the shape of ELO-Celo2's: the same best rate, and the same steep loss at high
  rates, where the 1-D parameters move at 20 × the rate (D40).
- At 1e-5 its best checkpoint is the last one (0.8702, 0.8712, 0.8722 at the last three validations);
  ELO-Celo2's was the one before the last (0.8765 at step 11,250, then 0.8763).
- The two arms start from the same point: the training loss of step 1 is 1.5014 for both (same data, same
  initial weights, and a learning rate of zero at step 0).
- The gradient's global norm had a median of 3.5 over the first 1,250 steps of the 1e-5 run, as in
  ELO-Celo2's, so the clip at 1.0 rescaled the steps here too.

## 6. Cost

One run took about 3 h 36 min from the job's start to its last heartbeat, validation and checkpoints included;
the six runs took about 21.7 GPU-hours. The median training step of the 1e-5 run was 977 ms, against 794 ms
for ELO-Celo2's run at the same rate: 183 ms more per step for the simulated circuit, close to the 150 ms the
benchmark of 2026-11-16 measured for the update alone. The full training step fits in the 12 GB of the GPU.
