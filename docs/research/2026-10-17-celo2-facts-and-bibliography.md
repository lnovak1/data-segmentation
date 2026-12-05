# Celo2, dataset and model: verified facts and bibliography

**Collected:** 2026-10-17, for the thesis and the article.
**Method:** each claim was checked on arXiv, GitHub (README, source, API), the Hugging Face API, Crossref, mlanthology or AAAI OJS. Claims are tagged **[V]** (verified, with the URL) or **[U]** (unverified). A local copy of the official `celo2_optax.py` that was read is kept in the session scratchpad, not in the repository.

## 1. Celo2: the paper

- Moudgil, Knyazev, Belilovsky. *Celo2: Towards Learned Optimization Free Lunch*. ICLR 2026. arXiv:2602.19142 (v1, 22 Feb 2026). OpenReview hxDB30LwVe. [V] https://arxiv.org/abs/2602.19142, https://mlanthology.org/iclr/2026/moudgil2026iclr-celo2/
- Predecessor: Moudgil, Knyazev, Lajoie, Belilovsky. *Celo: Training Versatile Learned Optimizers on a Compute Diet*. TMLR 2025, arXiv:2501.12670 (also an ICLR 2026 Journal Track poster). [V] https://arxiv.org/abs/2501.12670

## 2. Official code and weights

**Code** [V] https://github.com/amoudgl/celo2
- License MIT, "Copyright (c) 2026 Abhinav Moudgil".
- The optimizer is one self-contained JAX/Optax file, `celo2_optax.py` (613 lines). It also uses flax and dm-haiku.
- The file header says parts are adapted from google/learned_optimization (Apache-2.0).
- **API:**
  - `load_checkpoint(path)` loads the weights with `flax.serialization.from_bytes`.
  - `scale_by_celo2(theta, orthogonalize=True)` returns an `optax.GradientTransformation`.
- **README usage:** chain `scale_by_celo2` + `optax.add_decayed_weights(wd)` + `optax.scale_by_learning_rate(lr_schedule)`.
- **Routing in the README:** parameters with `ndim <= 1`, and paths containing `embed`, go to `optax.adamw(mult_1d * lr_schedule, 0.9, 0.95, wd)`. Everything else goes to Celo2.

**Weights** [V] https://huggingface.co/amoudgl/celo2
- Public and **not gated**. MIT license. Download is HTTP 200 with no authentication.
- `theta.state` is 1,833 bytes, flax msgpack. `config.json` is 637 bytes.
- `config.json` contains: task `fast_velo`, trainer `pes`, outer_lr 5e-5, 100k outer iterations, 8 tasks, unroll lengths 100–2000, truncation 50, reparameterisation augmentation over [1e-3, 1e3], step_mult 1e-3, weight_decay 0.
- `amoudgl/celo2-base` (fully learned, no orthogonalisation) also exists, with the same files and license. [V]

## 3. The update rule (what the article must describe)

All from the source and the paper [V].

**Per-parameter state**
- Momenta at decays 0.9, 0.99 and 0.999.
- An RMS accumulator at decay 0.95.
- Adafactor factored second moments at decays 0.9, 0.99 and 0.999.
- Gradients are clipped elementwise to ±1000 first.

**MLP features**
- g, clip(g, ±0.1), p, the three momenta, rms, m·rsqrt(rms) (×3), rsqrt(rms), the Adafactor-normalised gradient (×3), and g·rsqrt(rms).
- Tensors with 2 or more dimensions also get the factored row/column statistics, their rsqrt, and an Adafactor-scaled momentum.
- Count: 30 features for 2-D tensors and 15 for 1-D. The count is our own arithmetic from the code.
- Each feature is RMS-normalised over the last two axes.
- **No training-progress features**, because step-size tuning is left to the user.

**The MLP**
- 2 hidden layers of width 8, ReLU, 3 outputs. Only the **direction** output is used (`exp_mult = 0`).

**Newton–Schulz**
- Applied to tensors with 2 or more dimensions.
- 5 iterations, quintic coefficients (3.4445, −4.7750, 2.0315), as in Muon.

**Output**
- The update is divided by its own RMS, then multiplied by `rmsmult` (default 1).
- The step is p ← p − η·Δp − η·α·p (decoupled weight decay).

**Cost**
- About 1.3× Adam's runtime.
- About 5× parameter memory, against about 3× for Adam.

**Sharp edge stated in the README**
- Normalisation and orthogonalisation act on the **last two dimensions**.
- PyTorch convolution weights are (out, in, kH, kW), so they must be permuted or reshaped. This is our inference. PyLO's port does **not** do it.

**Left for us to set**
- Learning rate and its schedule.
- Weight decay.
- The 1-D learning-rate multiplier (`mult_1d`; **the paper gives no value**).
- The 1-D AdamW betas.
- `orthogonalize`, `rmsmult`, and the parameter-routing rule.

## 4. Meta-training and the paper's evaluation

**Meta-training** [V]
- 4 image-classification MLP tasks: MNIST, Fashion-MNIST, CIFAR-10 and SVHN, resized to 8×8.
- Trained with PES. Cost: 4.5 GPU-hours on one L40S (the README says under 6 hours on one A100).

**Evaluation tasks** [V]
- Language models: LM-30M, GPT-2 124M and GPT-3 XL 1.3B on FineWeb.
- ViT-Base on ImageNet.
- PPO on Atari.
- **No CNNs and no segmentation.** This is the gap our study fills.

**Protocol** [V]
- Celo2 learning rate: 7 log-spaced values in [1e-5, 1e-3].
- Weight decay: {0, 0.1, 10} for the LMs; 0.1 for ViT.
- Schedule: 5% warmup then cosine (LM), 2% warmup (ViT).
- Seed count: 5 for RL. **Not stated** for the LM and ViT experiments [U].

**Limitations stated by the authors**
- Runtime and memory overhead.
- The learning-rate schedule is not learned.
- Low precision is future work.
- Checkpoints were chosen with LM-30M as a proxy.

## 5. PyLO (reference only)

- https://github.com/Belilovsky-Lab/pylo, BSD-3-Clause. [V]
- `pylo.optim.CELO2` (`CELO2_naive.py`, `CELO2_cuda.py`) loads the **converted** weights `DiamondXL/celo2` (safetensors, Apache-2.0).
- Defaults: lr 1e-3, adam_betas (0.9, 0.95), use_adamw_for_1d=True. No reshaping of conv weights.
- Paper: arXiv:2506.10315. The venue (ICML 2025 / MLSys 2026) is [U].

## 6. Dataset: CariesXrays

- Chen, Fu, Liu, Pan, Lu, Zhang. AAAI 2024, 38(20):21940–21948, DOI 10.1609/aaai.v38i20.30196. [V] https://ojs.aaai.org/index.php/AAAI/article/view/30196
- **The README says 13,783 instances; our own count of the archives is 13,785.** Report our count, and note the difference.
- **No license or terms of use are published**: no LICENSE file, and the GitHub API says license=None [V]. The article should say the license is unspecified. Contact the authors (their e-mails are in the README) before publishing.

## 7. BibTeX

```bibtex
@inproceedings{moudgil2026celo2,
  title     = {{Celo2: Towards Learned Optimization Free Lunch}},
  author    = {Moudgil, Abhinav and Knyazev, Boris and Belilovsky, Eugene},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2602.19142}, archivePrefix = {arXiv}, primaryClass = {cs.LG},
  url       = {https://openreview.net/forum?id=hxDB30LwVe}
}
@misc{moudgil2026celo2code,
  author = {Moudgil, Abhinav}, title = {celo2: Optax implementation and pretrained weights},
  year = {2026}, howpublished = {\url{https://github.com/amoudgl/celo2}; \url{https://huggingface.co/amoudgl/celo2}},
  note = {MIT License}
}
@article{moudgil2025celo,
  title   = {{Celo: Training Versatile Learned Optimizers on a Compute Diet}},
  author  = {Moudgil, Abhinav and Knyazev, Boris and Lajoie, Guillaume and Belilovsky, Eugene},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  eprint  = {2501.12670}, archivePrefix = {arXiv},
  url     = {https://openreview.net/forum?id=SLqJbt4emY}
}
@misc{pylo,
  title = {{PyLO: Towards Accessible Learned Optimizers in PyTorch}},
  year = {2025}, eprint = {2506.10315}, archivePrefix = {arXiv},
  howpublished = {\url{https://github.com/Belilovsky-Lab/pylo}},
  note = {authors and venue not verified}
}
@inproceedings{chen2024cariesxrays,
  title     = {{CariesXrays}: Enhancing Caries Detection in Hospital-Scale Panoramic Dental X-rays via Feature Pyramid Contrastive Learning},
  author    = {Chen, Bingzhi and Fu, Sisi and Liu, Yishu and Pan, Jiahui and Lu, Guangming and Zhang, Zheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume = {38}, number = {20}, pages = {21940--21948}, year = {2024},
  doi = {10.1609/aaai.v38i20.30196}
}
@misc{Iakubovskii:2019,
  Author = {Pavel Iakubovskii}, Title = {Segmentation Models Pytorch}, Year = {2019},
  Publisher = {GitHub}, Journal = {GitHub repository},
  Howpublished = {\url{https://github.com/qubvel/segmentation_models.pytorch}}
}
@inproceedings{ronneberger2015unet,
  title = {{U-Net}: Convolutional Networks for Biomedical Image Segmentation},
  author = {Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention -- MICCAI 2015},
  publisher = {Springer International Publishing}, pages = {234--241}, year = {2015},
  doi = {10.1007/978-3-319-24574-4_28}
}
@inproceedings{he2016resnet,
  title = {Deep Residual Learning for Image Recognition},
  author = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle = {2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  publisher = {IEEE}, pages = {770--778}, year = {2016}, doi = {10.1109/CVPR.2016.90}
}
@inproceedings{loshchilov2019adamw,
  title = {Decoupled Weight Decay Regularization},
  author = {Loshchilov, Ilya and Hutter, Frank},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2019}, eprint = {1711.05101}, archivePrefix = {arXiv}
}
@misc{liu2025muon,
  title  = {Muon is Scalable for {LLM} Training},
  author = {Liu, Jingyuan and Su, Jianlin and Yao, Xingcheng and others},
  year   = {2025}, eprint = {2502.16982}, archivePrefix = {arXiv}, primaryClass = {cs.LG},
  note   = {Moonshot AI technical report}
}
@misc{jordan2024muon,
  author = {Jordan, Keller and Jin, Yuchen and Boza, Vlado and You, Jiacheng and Cesista, Franz and Newhouse, Laker and Bernstein, Jeremy},
  title  = {Muon: An optimizer for hidden layers in neural networks},
  year   = {2024}, howpublished = {\url{https://kellerjordan.github.io/posts/muon/}},
  note   = {author list and title not verified}
}
```

## 8. Muon (not an arm of the study; a stated limitation)

**Decision (2026-10-18):** Muon is **not** added to the study. The thesis states its absence as a limitation and as future work.

**Muon, Kimi/Moonlight variant** [V] https://arxiv.org/html/2502.16982 (Liu et al., Moonshot AI, v1 24 Feb 2025)
- Update: Nesterov momentum (μ = 0.95), then 5 Newton–Schulz steps with the same coefficients as Celo2 (3.4445, −4.7750, 2.0315).
- Scaling for scale-up: W ← W − η(0.2·√max(A,B)·O + λW). The 0.2·√max(A,B) factor matches AdamW's update RMS (about 0.2–0.4), so Muon reuses AdamW's lr and wd without retuning.
- Embeddings, LM head and RMSNorm stay on AdamW.
- Reported about 2× compute efficiency over AdamW (Muon needs about 52% of the FLOPs at compute-optimal settings). Moonlight: a 3B-active / 16B-total MoE trained on 5.7T tokens.
- Pretraining and fine-tuning with mismatched optimizers works worse (AdamW-pretrained + Muon SFT, and the reverse). This matters for an ImageNet-pretrained (AdamW/SGD) encoder.
- Optimizer memory: 1 buffer per parameter, against Adam's 2.

**What the Celo2 paper says about Muon** [V] https://arxiv.org/html/2602.19142 (Appendix A, Fig. 4, Fig. 7)
- Related Work: Celo2 incorporates "the Newton-Schulz orthogonalization from Muon into a learned framework inspired by Celo". The paper never calls it a "learned Muon".
- **The only head-to-head comparison is on GPT-2 124M (FineWeb). Final validation loss:**
  - Celo2 RMS×0.2: 3.35588
  - Kimi-Muon: 3.35636
  - default Celo2 (RMS 1): 3.36785
- Celo2 RMS×0.2 and Kimi-Muon "only differ in the update rule on which Orthogonalization is applied". Muon orthogonalizes the momentum; Celo2 orthogonalizes the MLP update.
- The Muon baseline swept 10 lr in [1e-4, 1.0] and did best at 0.01. Both arms used cosine with 5% warmup and wd 0.1.
- Ablation (Fig. 4, plot only, no numbers in the text): orthogonalization at test time alone already beats Celo2-base, and adding it during meta-training helps further.
- No Muon comparison on LM-30M, GPT-3 XL, ViT or PPO, and no runtime or memory comparison with Muon.

**Why its absence is a limitation for this study**
- Muon is the natural control for separating the effect of the orthogonalization from the effect of the learned rule. Without it (or Celo2-base), any Celo2 gain over AdamW cannot be attributed to the learned MLP.
- Conv geometry differs. This is our inference, not stated in either paper.
  - Keller Jordan's Muon flattens a conv kernel to (out, in·kH·kW) and orthogonalizes one matrix per layer.
  - Celo2 orthogonalizes the last two axes of the JAX layout (kH, kW, in, out), i.e. kH·kW separate in×out matrices.
  - A future Muon arm should state which of the two it uses.
- Our Celo2 config uses `rmsmult` = 1. Since the 1-D Adam branch shares the lr, the 0.2 multiplier would change the ratio of matrix lr to 1-D lr, which the lr sweep does not cover. State this as well.

**Future work:** add a Muon arm (one isolated file; lr inherited from AdamW through the 0.2·√max(A,B) rule, with a small screen of about 3 lr) and a Celo2-base arm.

## Addendum 2026-11-21: the value of `mult_1d` in the authors' own example

Read on 2026-11-21, after the review of the article (D48). [V]

- The README of `amoudgl/celo2` at commit `bb7fd56` (section "Usage") writes
  `scaled_lr_schedule = lambda step: mult_1d * lr_schedule(step)` and gives `mult_1d` no value.
- The same section links one example: `pretraining/optimizer.py`, lines 287-309, of `amoudgl/batch-size`
  (branch `celo2`). There the function is declared `def celo2(ckpt_path, learning_rate, weight_decay = 0.1,
  mult_1d: float = 20.0)`, and the call site carries the comment "mult_1d is used to scale the learning rate
  for the 1D params that are updated by AdamW, default in celo2 is 20.0".
- In that example the AdamW branch is given to the parameters whose path contains `embed` (the embeddings of a
  language model); every other parameter goes to Celo2. It has no batch normalization.
- So the only value the Celo2 authors give for the factor is 20, for embeddings; the ELO authors use 20 as well
  (D40). The study's Celo2 arm uses 1 (D13). The article states this and lists it among the settings that were
  not tuned.
