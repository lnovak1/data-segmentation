# Smoke run, 2026-12-01 (RTX 5070)

- `run_amp.sh 200 smoke` from a clean clone at a6be66e, ELO at f6744c9, in `~/segstudy/metatrain-amp/.venv`.
- 200 outer steps, exit 0, no non-finite value in `metrics.jsonl`; checkpoints `global_step2.pickle` (the first
  kept one, N0 = 2) and `global_step200.pickle`. The ELO checkout and the first environment were not modified.
- Compilation before the first step: about 94 s.
- Time per outer step, steps 20 to 200 (from the progress bar): **0.517 s**, so **about 14.4 h** for 100,000
  steps, below the 24 h stop rule. The smoke run of Quant-ELO-Celo2, measured the same way, gave 0.411 s
  (11.4 h projected; its real run took 11.6 h).
- `added.txt`: the packages added to the first environment's (PennyLane 0.45.1 and its dependencies); no package
  of the first environment changed (checked by `setup.sh`).
