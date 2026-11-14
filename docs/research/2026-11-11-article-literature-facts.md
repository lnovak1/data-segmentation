# Numbers the article quotes from other papers

**Collected:** 2026-11-11, while the article (`paper/main.tex`) was written.
**Method:** each fact was read on the page given and is restated here in our words. Tag: **[V]** verified on
that page. The numbers of the Celo2 paper and of Liu et al. (Muon) are in
`2026-10-17-celo2-facts-and-bibliography.md`. `paper/analysis/check_numbers.py` checks that the article still
says what these two notes say.

## VeLO

- Metz et al., *VeLO: Training Versatile Learned Optimizers by Scaling Up*, arXiv:2211.09760. The abstract says
  the optimizer was meta-trained with about four thousand TPU-months of compute. [V]
  https://arxiv.org/abs/2211.09760

## Duplicates between CIFAR training and test sets

- Barz and Denzler, *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*, Journal of Imaging 6(6):41,
  2020, arXiv:1902.00423. The abstract says that 3.3% of the CIFAR-10 test images and 10% of the CIFAR-100 test
  images have duplicates in the training set. [V] https://arxiv.org/abs/1902.00423

## Benchmark of optimizers

- Schmidt, Schneider and Hennig, *Descending through a Crowded Valley: Benchmarking Deep Learning Optimizers*,
  ICML 2021, arXiv:2007.01547 (v6). The paper compares fifteen optimizers on eight problems: the abstract gives
  the fifteen, Sections 1 and 2 give the eight deep learning problems. [V] https://arxiv.org/abs/2007.01547,
  https://arxiv.org/html/2007.01547v6
- Its second finding (abstract): evaluating several optimizers with their default parameters works about as well
  as tuning the hyperparameters of a single optimizer. [V] same pages
