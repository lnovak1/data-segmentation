# Review of the standalone files, with dropout and early stopping added (2026-11-02)

`celo2_garden/adamw_standalone.py` and `celo2_garden/celo2_standalone.py` were reviewed for MLOps practice and
for use in class, then given a training run with optional dropout and early stopping.

**None of this touches the study.** `train.py`, `model.py`, `optim.py` and the finished runs did not change,
and the study still uses no dropout or early stopping. Both features live in the training run of these two
files. `update`, the part held equal to the real arms, knows nothing about them.

## What the review found

| Finding | Why it matters | Change |
|---|---|---|
| The demo printed only the loss on the data it trained on | That number falls even while a model gets worse on new data | Three splits: training moves the weights, validation chooses them, test scores them once |
| It fitted a linear map to clean data | No hidden layer to drop out, no overfitting to stop | One hidden layer, noisy targets, few samples |
| The demo was written directly under `if __name__` | Nothing in it could be imported or tested | `make_data`, `init_params`, `dropout`, `predict`, `evaluate`, `fit`, `main` |
| Settings were written inside the code | Trying a new value meant editing the file | Command-line settings, with the defaults in one place |
| One seed set both the data and the weights | Two seeds differed in data as well, which hides what changed | `DATA_SEED` is fixed; `--seed` sets only the first weights and the dropout masks |
| A run left no record | Its result could not be traced to its settings or code | Every run ends with one line of JSON: settings, JAX version, the file's SHA-256 and the scores |
| A non-finite loss would have passed silently | The run would carry on with broken weights | `fit` raises `FloatingPointError` and names the step, as `train.py` stops |
| `fit` could have seen the test data | Choosing with the data that scores leaks information | The test data is not an argument of `fit`, so the leak cannot be written by accident |
| Two copies of the same training code can drift apart | A difference could be blamed on the optimizer | The two training parts are identical, 127 lines, and a test runs both with one plain SGD and requires equal runs |
| Celo2's weights table sat between the algorithm and the demo | 60 lines of numbers in the reading path | The table is now the last thing in the file |
| Celo2 used upstream's axis names `d0` and `d1` | The names say nothing, and `d1` is the smaller of the two | `largest` and `second` |
| The small constants in Celo2 were unexplained | Students ask why `1e-30` is there | One comment says what they are for |

Left as they were, on purpose:

- `update` and `schedule`: they must keep matching `optim.py`.
- The repeated code: each file has to stand alone, which an existing test enforces, so a test guards the copies
  instead of a shared module.
- No config files, experiment tracker, classes or type hints. One small file is the lesson, and the study's real
  practice can be seen in `train.py` and `records.py`.
- No checkpoints on disk. The best weights stay in memory, so a crash loses the run, but a run takes seconds.
  `train.py` is the real example; see `2026-11-02-crash-recovery.md`.

## The classroom problem

Samples of y = x·A + c + noise: 8 inputs, 4 outputs, noise of standard deviation 1, so no model can average a
loss below 1 on new data. There are 64 training, 128 validation and 256 test samples, and one hidden layer of 64
units. Each step uses all the training data, so one step is one epoch, for 500 steps. These sizes were chosen
because both optimizers clearly overfit on them.

## What was measured

`analysis/standalone_regularisation.py`, CPU, 5 seeds on one fixed dataset, one row per run in
`results/standalone_regularisation.csv`. Running it twice gave the same values. The tables show means. The
spread between seeds is about 0.02 to 0.13 on both losses.

Learning rate, without dropout or early stopping:

| lr | AdamW best val | Its best step | Celo2 best val | Its best step |
|---|---|---|---|---|
| 0.001 | 1.833 | 499 | 1.717 | 436 |
| 0.003 | 1.629 | 217 | 1.738 | 97 |
| 0.01 | 1.621 | 83 | 1.815 | 45 |
| 0.03 | 1.661 | 55 | 1.952 | 20 |

AdamW's default is 0.01, its lowest validation loss. Celo2's default is 0.003, which is **not** its lowest:
0.001 is lower by 0.021, but that is well inside the seed spread of 0.11, and at 0.001 the best step comes near
the end of the run, so early stopping would have nothing to show. It was chosen for the demonstration.

Dropout and early stopping, each at its default learning rate (AdamW 0.01, Celo2 0.003):

| Dropout | Patience | AdamW steps | Best step | Best val | Test | Celo2 steps | Best step | Best val | Test |
|---|---|---|---|---|---|---|---|---|---|
| 0 | off | 500 | 83 | 1.621 | 1.640 | 500 | 97 | 1.738 | 1.732 |
| 0 | 50 | 133 | 83 | 1.621 | 1.640 | 147 | 97 | 1.738 | 1.732 |
| 0 | 100 | 183 | 83 | 1.621 | 1.640 | 197 | 97 | 1.738 | 1.732 |
| 0.2 | off | 500 | 212 | 1.544 | 1.553 | 500 | 160 | 1.563 | 1.596 |
| 0.2 | 50 | 198 | 148 | 1.554 | 1.563 | 199 | 149 | 1.564 | 1.596 |
| 0.2 | 100 | 286 | 186 | 1.548 | 1.557 | 260 | 160 | 1.563 | 1.596 |
| 0.5 | off | 500 | 288 | 1.628 | 1.632 | 500 | 205 | 1.613 | 1.650 |
| 0.5 | 50 | 207 | 157 | 1.694 | 1.731 | 213 | 163 | 1.622 | 1.668 |
| 0.5 | 100 | 388 | 288 | 1.628 | 1.632 | 275 | 175 | 1.618 | 1.668 |

- **Both overfit.** Without dropout the validation loss ends at 2.006 from a best of 1.621 for AdamW, and at
  3.234 from a best of 1.738 for Celo2. Every row keeps the best weights, which is why those late losses do not
  reach the Test column.
- **Without dropout, early stopping costs nothing.** It finds the full run's best step on all 5 seeds and, at
  patience 100, saves 317 of 500 steps for AdamW and 303 for Celo2.
- **Dropout 0.2 helps both.** At patience 100 it lowers validation and test loss on all 5 seeds: test goes from
  1.640 to 1.557 for AdamW and from 1.732 to 1.596 for Celo2.
- **More dropout is not better.** At 0.5, Celo2 still improves on all 5 seeds, but AdamW's validation loss
  improves on only 2 of 5 and its test loss on 3 of 5.
- **Dropout needs more patience.** It moves the best step later, so patience 50 can stop too soon. For AdamW at
  dropout 0.5, patience 50 found the full run's best step on 0 of 5 seeds (test 1.731 against 1.632) and patience
  100 on 5 of 5. That is why the default is 100, not the 50 first written.

These numbers describe one small dataset and only 5 seeds. They do not compare the optimizers, and they say
nothing about the U-Net: whether either feature would help the study has not been measured.

## How it was checked

- **The optimizers did not change.** Compared with the files before this review, AdamW's optimizer code is the
  same line for line, and Celo2's differs only by the axis names and one comment. The 347 weights are identical.
- **Still equal to the real arms.** `tests/test_standalone.py` passes, and `analysis/standalone_float64.py` gives
  3.3e-16 for AdamW and 5.6e-16 for Celo2. The note of 2026-11-01 says 4.7e-16 for Celo2; the file as it was
  before this review also gives 5.551e-16 under WSL, so the difference is not from this work.
- **The training parts are the same.** They were compared line by line, 127 lines, and they match.
- **The tests were tested.** `analysis/mutation_check.py standalone` breaks a copy of the code in 25 ways, such as
  no scaling in dropout, one key for every step, patience off by one, returning the last weights, and `--dropout`
  being ignored. The first run caught 24. The one it missed was dropout left on during evaluation: the test
  compared two runs, and that bug changes both alike. `test_evaluation_uses_every_unit`, whose answer is worked
  out by hand, closed the gap, and all 25 were then caught.
