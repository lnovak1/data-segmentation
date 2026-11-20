# The result of Quant-ELO-Celo2 (2026-11-19)

The arm's test evaluation ran once, on 2026-11-19, and the report was rebuilt from MLflow
(`reports/coco_person/`). This note states the outcome of the comparison fixed in D44 before the arm had any
run, with what it does and does not show.

## 1. The planned comparison: no gain

**Quant-ELO-Celo2 − ELO-Celo2, test micro Dice, paired by fold: −0.0044, 95% t-interval [−0.0071, −0.0016].**
The interval lies below zero. By the rule of D44 ("a gain" means the interval lies above zero; every other
outcome is "no gain") the result is **no gain**: with the quantum layer, the optimizer scored lower than
ELO-Celo2 on this task, in each of the five folds.

| Fold | Quant-ELO-Celo2 | ELO-Celo2 | Difference |
|---|---|---|---|
| 0 | 0.8665 | 0.8710 | −0.0045 |
| 1 | 0.8640 | 0.8711 | −0.0070 |
| 2 | 0.8707 | 0.8718 | −0.0011 |
| 3 | 0.8657 | 0.8696 | −0.0039 |
| 4 | 0.8669 | 0.8721 | −0.0052 |
| Mean (sd) | 0.8668 (0.0025) | 0.8711 (0.0010) | −0.0044 (0.0022) |

The secondary interval agrees: the paired bootstrap of the two fold ensembles over the 5,000 test images
gives −0.0038, [−0.0056, −0.0021] (ensembles: 0.8759 against 0.8797).

## 2. Beside the other arms

| Arm | Test micro Dice, mean of 5 folds (sd) | Fold ensemble |
|---|---|---|
| ELO-Celo2 | 0.8711 (0.0010) | 0.8797 |
| Quant-ELO-Celo2 | 0.8668 (0.0025) | 0.8759 |
| AdamW | 0.8648 (0.0022) | 0.8732 |
| Celo2 | 0.8616 (0.0019) | 0.8713 |

- **Against AdamW** (in `added_arms.csv`): +0.0020, t-interval [−0.0011, +0.0051], which includes zero. The
  bootstrap of the ensembles gives +0.0027, [+0.0010, +0.0044], which does not. The two intervals disagree,
  and the fold-paired one decides (D12, D44): the two are not told apart.
- **Against Celo2** (not a row of `added_arms.csv`; computed here from `per_fold.csv` with the same function):
  +0.0052, t-interval [+0.0028, +0.0075].

Neither of these two was the planned comparison.

## 3. What this shows, and what it does not

- It shows that this update rule, meta-trained once on the same four tasks with the same code, did worse
  than the published ELO-Celo2 on this segmentation task, and that the difference is larger than the
  fold-to-fold variation.
- It does **not** show that the quantum layer is the cause. ELO-Celo2 was not meta-trained again here: the
  two arms also differ by the meta-training run, the machine, the software versions and the checkpoint
  published (D44). On the meta-training tasks themselves the two sets of weights were about equally good
  (`2026-11-17-quant-elo-celo2-metatraining.md`), so the gap appeared on the task neither had seen.
- One meta-training run, one circuit, one dataset, one model, one training budget, one seed per fold. "No
  gain" says that this circuit, trained this way, did not help; not that no circuit can.
- The test set has now been scored by four arms, and this one was designed knowing the first three results.

## 4. Other facts of the runs

- Learning rate 1e-5, selected by the rule on fold 0 (D46), the same as Celo2 and ELO-Celo2.
- All ten training runs of the arm (six of the screen, four more of the cross-validation) and the test
  evaluation came from one commit, `a59f7c7`, with one configuration hash, `c415cced…`.
- A training step took a median of 977 ms against 794 ms for ELO-Celo2: the simulated circuit costs about
  23% more time per step, for a lower score.
- In the report's figure the fourth line is yellow and dashed; in the right panel (training loss) the arm
  drawn last covers the others, as before.
