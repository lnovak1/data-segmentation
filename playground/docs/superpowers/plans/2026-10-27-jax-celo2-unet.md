# Celo2 vs AdamW ResNet18-UNet (pure JAX) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train smp 0.6.0's default ResNet18-UNet in pure JAX on CariesXrays with Celo2 and with AdamW, under identical conditions, and record everything a paper needs.

**Architecture:** Flat Python modules in `playground/` (config, prep, data, model, optim, losses, metrics, records, train, sweep, bench, viz) plus `tools/` for the two Windows-only helpers. Data is prepared once into fixed-size `.npy` arrays; training is two jitted functions with fixed shapes; every run writes a self-describing folder.

**Tech Stack:** Python 3.12, jax/jaxlib 0.12.0.1, flax 0.12.12 (Linen), optax 0.2.8, celo2-optax @ `bb7fd561`, safetensors, huggingface_hub, numpy, scipy, Pillow, OpenCV, pytest. PyTorch + segmentation-models-pytorch 0.6.0 only in `tools/export_smp_reference.py`.

**Spec:** `playground/docs/superpowers/specs/2026-10-27-jax-celo2-unet-design.md`. Facts it relies on: `playground/docs/findings/`.

## Global Constraints

- Commands run from `playground/`, except Stage A (Task 2), which runs from the repository root.
- Development and tests run in the Windows venv `playground/.venv` (CPU JAX). Before training, the full test suite runs again in the WSL venv (Task 16). Tests use `.venv/Scripts/python.exe -m pytest`; in WSL, `~/caries-jax/.venv/bin/python -m pytest`.
- Versions: jax/jaxlib 0.12.0.1, flax 0.12.12, optax 0.2.8, dm-haiku 0.0.17, `celo2-optax @ git+https://github.com/amoudgl/celo2.git@bb7fd561872f427ce47f97bc97992de009d5b313`. Fallback set if Celo2 fails on jax 0.12: jax/jaxlib 0.11.2, flax 0.12.10, optax 0.2.8, dm-haiku 0.0.17.
- `torch` is imported only by `tools/export_smp_reference.py` (in `playground/.venv-torch`).
- Preprocessing: centre crop 1920×1280 at offsets `((W−1920)//2, (H−1280)//2)`, then ×0.6 to 1152×768 (Pillow `BOX`); boxes rounded outward (floor min corner, ceil max corner), exclusive max.
- Training crops 512×512, batch 8, lesion-centred with probability 0.5 and uniform jitter ±128 px; eval on whole 1152×768 images.
- Input encoding: uint8 ÷ 255, repeated to 3 channels, mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225); NHWC float32.
- Model: NHWC, kernels (kh, kw, in, out), explicit symmetric padding (stem 3, 3×3 convs 1, max-pool 1 with −∞), never `'SAME'`; BatchNorm `momentum=0.9`, `epsilon=1e-5`; fp32.
- Encoder weights: `smp-hub/resnet18.imagenet` at revision `3f2325ff978283d47aa6a1d6878ca20565622683`. Celo2 weights: `celo2/theta.state`, SHA-256 `3cc2eb5faa73dc2636257cff206e5e146ffbfc69f1497cb069173c119fa49159`.
- Relative paths in `config.cfg` resolve against the config file's directory, never the CWD.
- Every failure listed in spec §12 is an exception with the offending ids or names in its message; nothing fails silently.
- Git: track code, configs, docs and small CSV/JSON results; never the dataset, `.npy`, checkpoints, prediction PNGs or venvs. Conventional commit subjects with scope `playground`; every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- **Split sizes that are not multiples of `eval_batch_size`** (dentseg's group allocation overshoots by up to one group): evaluation pads the last batch to the fixed shape and drops the padded outputs, without recompiling. Test in Task 8.
- **Images with no lesion** (34 of them) in the lesion-centred crop path: the crop falls back to a uniform position instead of crashing. Test in Task 8.
- **Re-running `prep.py` over an existing or half-written output folder:** it builds into a temporary folder and replaces the output only on success, so a crash never leaves mixed files. Test in Task 3.
- **Resuming a run whose `config.cfg` changed** since it started: refuse to resume and name the differing keys. Test in Task 12.
- **Running from another working directory** (WSL, the sweep): relative config paths still resolve against the config file. Test in Task 1.

---

### Task 1: Scaffold, configuration and environment check

**Files:**
- Create: `playground/.gitignore`, `playground/pytest.ini`, `playground/requirements-dev.txt`, `playground/config.cfg`, `playground/config.py`, `playground/tests/conftest.py` (fixtures `cfg` = `load_config` of the shipped `config.cfg`; `tmp_cfg` = factory `tmp_cfg(edits: dict[str, dict[str, str]]) -> Path` that writes an edited copy of `config.cfg` into `tmp_path`)
- Test: `playground/tests/test_config.py`, `playground/tests/test_env.py`

**Interfaces:**
- Produces: `class ConfigError(Exception)`; `load_config(path: Path) -> dict[str, dict[str, Any]]` (typed values; list-typed keys always return lists; `encoder_sha256` empty → `None`; path keys returned as absolute `Path`); `@dataclass(frozen=True) class RunSpec(arm: str, lr: float, seed: int)` with property `name -> str` = `f"lr{lr:g}_seed{seed}"`; `expand_runs(cfg) -> list[RunSpec]` (arms in config order, then each arm's own `lr` list, then `seeds`); `config_diff(a: dict, b: dict) -> list[str]` (dotted keys that differ).

- [ ] **Step 1: Environment.** `.gitignore` ignores `.venv/`, `.venv-torch/`, `dataset/`, `celo2/.cache/`, `outputs/`, `runs/**/checkpoint_*/`, `runs/**/predictions_*/`, `*.npy`, `*.npz`, `*.safetensors`, `__pycache__/`. `pytest.ini`: `testpaths = tests`, `pythonpath = .`, markers `network`, `parity`, `slow`. `requirements-dev.txt` lists the Global Constraints versions plus `safetensors`, `huggingface_hub`, `scipy`, `pillow`, `opencv-python-headless`, `pytest`. Install it into `.venv`.

Run: `.venv/Scripts/python.exe -m pip install -r requirements-dev.txt` then `.venv/Scripts/python.exe -c "import jax, flax, optax, celo2_optax; print(jax.__version__, flax.__version__, optax.__version__)"`
Expected: `0.12.0.1 0.12.12 0.2.8`. If pip changed jax's version, stop and record it.

- [ ] **Step 2: Write the failing environment test** (`tests/test_env.py`)

```python
def test_celo2_update_runs_on_toy_tree():
    import jax, jax.numpy as jnp, optax
    from celo2_optax import load_checkpoint, scale_by_celo2
    theta = load_checkpoint("celo2/theta.state")
    params = {"w": jnp.ones((3, 3, 4, 8)), "b": jnp.zeros((8,))}
    tx = optax.chain(scale_by_celo2(theta, orthogonalize=True), optax.scale(-1e-3))
    state = tx.init({"w": params["w"]})
    upd, _ = tx.update({"w": jnp.full((3, 3, 4, 8), 0.1)}, state, {"w": params["w"]})
    assert upd["w"].shape == (3, 3, 4, 8) and bool(jnp.all(jnp.isfinite(upd["w"])))
```

- [ ] **Step 3: Run it.** `.venv/Scripts/python.exe -m pytest tests/test_env.py -v`. Expected: PASS. If it fails inside haiku or celo2_optax, reinstall the fallback set from Global Constraints, re-run, and note the outcome in `requirements-dev.txt` as a comment.

- [ ] **Step 4: Write the failing config tests** (`tests/test_config.py`), using `tmp_path` copies of `config.cfg`:

```python
def test_single_values_become_lists(cfg):           # shipped config.cfg
    assert cfg["run"]["arms"] == ["celo2", "adamw"] and cfg["run"]["seeds"] == [0]
    assert cfg["optim.celo2"]["lr"] == [1e-4] and cfg["model"]["encoder_sha256"] is None
def test_lists_and_expand_runs(tmp_cfg):
    runs = expand_runs(load_config(tmp_cfg({"optim.celo2": {"lr": "1e-5, 1e-4"}, "run": {"seeds": "0, 1"}})))
    assert [(r.arm, r.lr, r.seed) for r in runs][:2] == [("celo2", 1e-5, 0), ("celo2", 1e-5, 1)]
    assert len(runs) == 6 and runs[0].name == "lr1e-05_seed0"
def test_unknown_key_and_section_raise(tmp_cfg):
    with pytest.raises(ConfigError, match="train.foo"): load_config(tmp_cfg({"train": {"foo": "1"}}))
    with pytest.raises(ConfigError, match="bar"): load_config(tmp_cfg({"bar": {"x": "1"}}))
def test_paths_resolve_against_config_dir(tmp_cfg, tmp_path, monkeypatch):
    path = tmp_cfg({}); monkeypatch.chdir(tmp_path.parent)          # CWD elsewhere
    assert load_config(path)["optim.celo2"]["theta"] == path.parent / "celo2" / "theta.state"
def test_config_diff_names_keys(cfg):
    other = copy.deepcopy(cfg); other["train"]["epochs"] = 41
    assert config_diff(cfg, other) == ["train.epochs"]
```

- [ ] **Step 5: Run to verify they fail** (`ModuleNotFoundError: config`).

- [ ] **Step 6: Write `config.cfg`** exactly as spec §5, plus `[model] pretrained = true` (tests set it false so they never download), and `[data] dir = ../data/cariesxrays_jax`. **Implement `config.py`** with a `SCHEMA: dict[str, dict[str, type | tuple]]` (keys: every key in spec §5; types int, float, bool, str, path, list[float], list[int], list[str]); `configparser` with `inline_comment_prefixes=(";",)`; arms must be a subset of {"celo2", "adamw"}; each arm in `arms` needs its `[optim.<arm>]` section.

- [ ] **Step 7: Run all tests.** `.venv/Scripts/python.exe -m pytest tests/test_config.py tests/test_env.py -v`. Expected: PASS.

- [ ] **Step 8: Commit** `.gitignore pytest.ini requirements-dev.txt config.cfg config.py tests/test_config.py tests/test_env.py docs/ analysis/` with `feat(playground): config, scaffold and Celo2 environment check`.

### Task 2: Zip tool and Stage A (patient-disjoint splits)

**Files:**
- Create: `playground/tools/zip_for_dentseg.py`
- Test: `playground/tests/test_zip_for_dentseg.py`

**Interfaces:**
- Produces: `make_zips(dataset_dir: Path, out_dir: Path) -> dict[str, int]` (entries written per archive). Stage A outputs in `../data/cariesxrays/`: `images/<id>.png`, `boxes.json`, `groups.json`, `group_decisions.json`, `splits.json`, `prep_report.json`.

- [ ] **Step 1: Write the failing test**

```python
def test_entries_use_forward_slashes_and_six_digit_ids(tmp_path):
    for name in ("000415.jpg", "notes.txt"): (tmp_path / "ds/JPEGImages").mkdir(parents=True, exist_ok=True); (tmp_path / "ds/JPEGImages" / name).write_bytes(b"x")
    (tmp_path / "ds/Annotations").mkdir(); (tmp_path / "ds/Annotations/000415.xml").write_text("<a/>")
    counts = make_zips(tmp_path / "ds", tmp_path / "out")
    with zipfile.ZipFile(tmp_path / "out/JPEGImages.zip") as z:
        assert z.namelist() == ["JPEGImages/000415.jpg"] and z.infolist()[0].compress_type == zipfile.ZIP_STORED
    assert counts == {"JPEGImages.zip": 1, "Annotations.zip": 1}
```

- [ ] **Step 2: Run it to verify it fails**, then **implement `make_zips`** (only `^\d{6}\.jpg$` / `^\d{6}\.xml$`, sorted, `ZIP_STORED`) with a CLI `--dataset dataset --out ../data/cariesxrays_src`. Run again: PASS.

- [ ] **Step 3: Build the zips.** `.venv/Scripts/python.exe tools/zip_for_dentseg.py`. Expected: `{"JPEGImages.zip": 6000, "Annotations.zip": 6000}`.

- [ ] **Step 4: Stage A, from the repository root** (dentseg venv, CPU torch):

```bash
py -3.12 -m venv training/.venv
training/.venv/Scripts/python -m pip install -e "training[dev]"
training/.venv/Scripts/python training/scripts/prepare_cariesxrays.py extract --src data/cariesxrays_src --out data/cariesxrays
training/.venv/Scripts/python training/scripts/review_groups.py candidates --data data/cariesxrays
training/.venv/Scripts/python training/scripts/review_groups.py sheet --data data/cariesxrays
```

Expected: 6,000 PNGs in `data/cariesxrays/images/`; `boxes.json` with 13,784 boxes; `grouping/review/index.html` exists.

- [ ] **Step 5: The user reviews** `data/cariesxrays/grouping/review/index.html` and saves the export as `data/cariesxrays/group_decisions.json`. Wait for it.

- [ ] **Step 6: Finalize and split** (repository root):

```bash
training/.venv/Scripts/python training/scripts/review_groups.py finalize --data data/cariesxrays
training/.venv/Scripts/python training/scripts/prepare_cariesxrays.py split --data data/cariesxrays
```

Expected: `splits.json` with test ≈ 1,200, val ≈ 600, train the rest (counts printed); `load_splits` raises no `SplitLeakError`.

- [ ] **Step 7: Commit** `tools/zip_for_dentseg.py tests/test_zip_for_dentseg.py` with `feat(playground): zip the dataset folders for dentseg's extract`. (Stage A outputs live in the git-ignored `data/`.)

### Task 3: Preprocessing (`prep.py`)

**Files:**
- Create: `playground/prep.py`
- Test: `playground/tests/test_prep.py`

**Interfaces:**
- Consumes: Stage A outputs (Task 2).
- Produces: `class PrepError(Exception)`; `crop_offsets(w: int, h: int) -> tuple[int, int]`; `transform_box(box: dict, cx: int, cy: int) -> dict` (keys box_id, xmin, ymin, xmax, ymax at 1152×768); `prepare_image(gray: np.ndarray) -> np.ndarray` (uint8 768×1152); `check_group_disjoint(splits: dict, groups: dict) -> None`; `run_prep(src: Path, out: Path) -> dict` (the report). Output folder layout of spec §3 Stage B: `images_{train,val,test}.npy`, `index.json`, `boxes.json`, `prep_report.json`.

- [ ] **Step 1: Write the failing tests**

```python
def test_offsets():
    assert crop_offsets(2440, 1280) == (260, 0) and crop_offsets(2648, 1304) == (364, 12) and crop_offsets(1932, 1280) == (6, 0)
    with pytest.raises(PrepError, match="1900x1280"): crop_offsets(1900, 1280)
def test_box_outward_rounding():
    b = transform_box({"box_id": "000415_b00", "xmin": 1753, "ymin": 508, "xmax": 1825, "ymax": 628}, 260, 0)
    assert (b["xmin"], b["ymin"], b["xmax"], b["ymax"]) == (895, 304, 939, 377)
def test_box_crossing_crop_edge_raises():
    with pytest.raises(PrepError, match="000001_b00"): transform_box({"box_id": "000001_b00", "xmin": 100, "ymin": 10, "xmax": 150, "ymax": 60}, 260, 0)
def test_prepare_image_shape_and_dtype():
    out = prepare_image(np.full((1280, 2440), 7, np.uint8)); assert out.shape == (768, 1152) and out.dtype == np.uint8 and out.max() == 7
def test_group_leak_raises():
    with pytest.raises(PrepError, match="g1"): check_group_disjoint({"train": ["a"], "val": ["b"], "test": []}, {"a": "g1", "b": "g1"})
def test_run_prep_on_synthetic_src(synthetic_src, tmp_path):     # 3 images 2440x1280 (one with no box), splits/groups/boxes json
    report = run_prep(synthetic_src, tmp_path / "out")
    assert np.load(tmp_path / "out/images_train.npy", mmap_mode="r").shape[1:] == (768, 1152)
    assert report["boxes_in"] == report["boxes_kept"] and "sha256" in report
def test_failed_run_leaves_previous_output_untouched(synthetic_src, tmp_path):
    run_prep(synthetic_src, tmp_path / "out"); before = (tmp_path / "out/prep_report.json").read_bytes()
    corrupt_one_box_to_cross_the_edge(synthetic_src)
    with pytest.raises(PrepError): run_prep(synthetic_src, tmp_path / "out")
    assert (tmp_path / "out/prep_report.json").read_bytes() == before and not list(tmp_path.glob("out.tmp*"))
```

`synthetic_src` (a Task 2-shaped `--src` folder in `tmp_path`) and `corrupt_one_box_to_cross_the_edge` are defined in `test_prep.py`.

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement `prep.py`.** Scale boxes with exact integers (0.6 = 3/5): min corner `(3·v)//5`, max corner `−((−3·v)//5)`; never float `floor`/`ceil`. Build into `out.tmp/` and `os.replace` it over `out/` only after every check passes; write `.npy` with `np.lib.format.open_memmap` (train is ≈3.7 GB). The report carries: transform parameters, `boxes_in`, `boxes_kept`, smallest/p1/p5/median shorter side, nested boxes (every pixel covered by another box, as in `analysis/dataset_checks.py`), images per split, and SHA-256 of every input and output file. CLI defaults `--src ../data/cariesxrays --out ../data/cariesxrays_jax`.

- [ ] **Step 4: Run the tests.** Expected: PASS.

- [ ] **Step 5: Run on the real data** (after Task 2). `.venv/Scripts/python.exe prep.py`. Expected in `prep_report.json`: `boxes_in` 13784, `boxes_kept` 13784, smallest side 11, 5 nested boxes (`005738` b06, `024207` b03, `026399` b11 and b12, `027094` b02), split counts equal to `splits.json`.

- [ ] **Step 6: Commit** `prep.py tests/test_prep.py` with `feat(playground): crop, scale and pack CariesXrays for JAX`.

### Task 4: Flax ResNet18-UNet (`model.py`)

**Files:**
- Create: `playground/model.py`
- Test: `playground/tests/test_model.py`

**Interfaces:**
- Produces: `class UNetResNet18(nn.Module)` with `__call__(x: jax.Array, train: bool) -> jax.Array` (logits N×H×W×1) and `encode(x, train) -> list[jax.Array]` (6 features). Submodule names mirror smp so the converter is a rename: `encoder/{conv1,bn1,layer{1..4}_{0,1}/{conv1,bn1,conv2,bn2,downsample_conv,downsample_bn}}`, `decoder/blocks_{0..4}/{conv1,conv2}/{conv,bn}`, `segmentation_head/conv`. `init_variables(rng: jax.Array, input_hw: tuple[int, int] = (512, 512)) -> dict` (`{"params", "batch_stats"}`, smp-style decoder/head init).

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("hw", [(512, 512), (768, 1152)])
def test_feature_and_logit_shapes(hw):
    m, v = UNetResNet18(), init_variables(jax.random.key(0), hw)
    x = jnp.zeros((1, *hw, 3))
    feats = m.apply(v, x, False, method=UNetResNet18.encode)
    assert [f.shape[-1] for f in feats] == [3, 64, 64, 128, 256, 512]
    assert [f.shape[1] for f in feats] == [hw[0] // s for s in (1, 2, 4, 8, 16, 32)]
    assert m.apply(v, x, False).shape == (1, *hw, 1)
def test_rejects_sizes_not_multiple_of_32():
    with pytest.raises(AssertionError): UNetResNet18().apply(init_variables(jax.random.key(0)), jnp.zeros((1, 500, 512, 3)), False)
def test_stem_padding_is_symmetric():               # an impulse at (0, 0) must reach output (0, 0) through the kernel centre tap (3, 3)
    ...  # set stem kernel to zeros except [3, 3, 0, 0] = 1, bn1 to identity; encode an image with a single 1 at pixel (0, 0); assert feats[1][0, 0, 0, 0] == 1
def test_decoder_init_matches_smp_rules():
    p = init_variables(jax.random.key(0))["params"]
    k = p["decoder"]["blocks_0"]["conv1"]["conv"]["kernel"]; fan_in = np.prod(k.shape[:3])
    assert float(jnp.abs(k).max()) <= np.sqrt(6 / fan_in) and "bias" not in p["decoder"]["blocks_0"]["conv1"]["conv"]
    assert float(jnp.abs(p["segmentation_head"]["conv"]["bias"]).max()) == 0.0
```

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement `model.py`** per spec §4. Decoder conv init `nn.initializers.variance_scaling(2.0, "fan_in", "uniform")`, head `nn.initializers.xavier_uniform()`, biases zeros, BN scale 1 bias 0. Resize with `jax.image.resize(..., method="nearest")` to the skip's (H, W). `use_running_average=not train`.

- [ ] **Step 4: Run the tests.** Expected: PASS.

- [ ] **Step 5: Commit** `model.py tests/test_model.py` with `feat(playground): Flax copy of smp 0.6.0's ResNet18-UNet`.

### Task 5: Weights: converter and pinned download (`model.py`)

**Files:**
- Modify: `playground/model.py`
- Create: `playground/tests/smp_names.py` (test helper `to_smp_names(variables) -> dict[str, np.ndarray]`: the inverse rename, HWIO → OIHW, with `encoder.` prefixes, as smp's full state dict names them)
- Test: `playground/tests/test_weights.py`

**Interfaces:**
- Consumes: `UNetResNet18`, `init_variables` (Task 4).
- Produces: `class WeightsError(Exception)`; `convert_smp_state(arrays: dict[str, np.ndarray], *, encoder_only: bool) -> dict` (`{"params", "batch_stats"}` subtree(s); encoder-only keys have no `encoder.` prefix and may include `fc.*`, which is dropped; `num_batches_tracked` dropped; any other unmapped, missing or mis-shaped tensor raises `WeightsError` naming it); `download_encoder(repo: str, revision: str, sha256: str | None) -> tuple[Path, str]` (path and actual SHA-256; mismatch raises); `pretrained_variables(rng, cfg) -> dict` (Task 4's init with the encoder subtree replaced).

- [ ] **Step 1: Write the failing tests**

```python
def test_round_trip_through_smp_names():
    v = init_variables(jax.random.key(0))
    back = convert_smp_state(to_smp_names(v), encoder_only=False)   # test helper: inverse rename + HWIO→OIHW
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), v, back))
def test_unmapped_missing_and_shape_errors():
    s = to_smp_names(init_variables(jax.random.key(0)))
    with pytest.raises(WeightsError, match="decoder.blocks.9"): convert_smp_state({**s, "decoder.blocks.9.x": np.zeros(1)}, encoder_only=False)
    with pytest.raises(WeightsError, match="segmentation_head.0.weight"): convert_smp_state({k: a for k, a in s.items() if k != "segmentation_head.0.weight"}, encoder_only=False)
def test_encoder_only_drops_fc_and_counters():
    enc = {k[len("encoder."):]: a for k, a in to_smp_names(init_variables(jax.random.key(0))).items() if k.startswith("encoder.")}
    convert_smp_state({**enc, "fc.weight": np.zeros((1000, 512)), "bn1.num_batches_tracked": np.zeros((), np.int64)}, encoder_only=True)
@pytest.mark.network
def test_pinned_encoder_downloads_and_converts():
    path, sha = download_encoder("smp-hub/resnet18.imagenet", "3f2325ff978283d47aa6a1d6878ca20565622683", None)
    assert len(sha) == 64 and convert_smp_state(safetensors.numpy.load_file(path), encoder_only=True)
    with pytest.raises(WeightsError, match="sha256"):
        download_encoder("smp-hub/resnet18.imagenet", "3f2325ff978283d47aa6a1d6878ca20565622683", "0" * 64)
```

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement** in `model.py`: conv OIHW → HWIO with `np.transpose(w, (2, 3, 1, 0))`; BN `weight/bias → scale/bias` in params, `running_mean/running_var → mean/var` in batch_stats; smp Conv2dReLU indices `.0` = conv, `.1` = BN; downsample `.0`/`.1`. `download_encoder` uses `huggingface_hub.hf_hub_download(repo, "model.safetensors", revision=revision)`.

- [ ] **Step 4: Run the tests**, including the network one. Expected: PASS. **Write the printed SHA-256 into `config.cfg` `encoder_sha256`.**

- [ ] **Step 5: Commit** `model.py config.cfg tests/test_weights.py` with `feat(playground): smp weight converter and pinned encoder download`.

### Task 6: smp 0.6.0 reference and the parity gate

**Files:**
- Create: `playground/tools/export_smp_reference.py`, `playground/tests/test_parity.py`

**Interfaces:**
- Consumes: `convert_smp_state`, `UNetResNet18` (Tasks 4–5).
- Produces: `../data/smp_reference/{smp_unet_r18_ref.safetensors, smp_unet_r18_io.npz, smp_unet_r18_meta.json}`; npz keys `x512, y512, x768, y768` (NCHW, float32).

- [ ] **Step 1: Torch venv** (Windows):

```bash
py -3.12 -m venv .venv-torch
.venv-torch/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-torch/Scripts/python -m pip install segmentation-models-pytorch==0.6.0 safetensors numpy
```

- [ ] **Step 2: Implement `export(out_dir: Path, seed: int = 0) -> None`.** `torch.manual_seed(seed)`; `smp.Unet("resnet18", encoder_weights="imagenet", classes=1)`; for every `BatchNorm2d`, overwrite from a seeded `torch.Generator`: `running_mean ~ N(0, 0.1)`, `running_var ~ U(0.5, 1.5)`, `weight ~ U(0.5, 1.5)`, `bias ~ N(0, 0.1)`; `eval()`; inputs `N(0, 1)` of shape (1, 3, 512, 512) and (1, 3, 768, 1152); outputs under `torch.no_grad()`; meta = torch and smp versions, seed. Run: `.venv-torch/Scripts/python tools/export_smp_reference.py --out ../data/smp_reference`. Expected: three files, `meta.json` shows `"smp": "0.6.0"`.

- [ ] **Step 3: Write the parity test**

```python
REF = Path(__file__).parents[1] / "../data/smp_reference"
@pytest.mark.parity
@pytest.mark.skipif(not (REF / "smp_unet_r18_io.npz").exists(), reason="run tools/export_smp_reference.py first")
@pytest.mark.parametrize("size", ["512", "768"])
def test_flax_matches_smp(size):
    v = convert_smp_state(safetensors.numpy.load_file(REF / "smp_unet_r18_ref.safetensors"), encoder_only=False)
    io = np.load(REF / "smp_unet_r18_io.npz")
    with jax.default_matmul_precision("highest"):
        y = UNetResNet18().apply(v, jnp.asarray(io[f"x{size}"].transpose(0, 2, 3, 1)), False)
    assert float(jnp.abs(y - io[f"y{size}"].transpose(0, 2, 3, 1)).max()) <= 1e-4
```

- [ ] **Step 4: Run it.** `.venv/Scripts/python.exe -m pytest tests/test_parity.py -v`. Expected: 2 PASSED (not skipped). If it fails, fix `model.py`/the converter, never the tolerance.

- [ ] **Step 5: Commit** `tools/export_smp_reference.py tests/test_parity.py` with `test(playground): parity with smp 0.6.0 gates training`.

### Task 7: Optimizers (`optim.py`)

**Files:**
- Create: `playground/optim.py`
- Test: `playground/tests/test_optim.py`

**Interfaces:**
- Consumes: `load_config` (Task 1); `init_variables` (Task 4) in tests.
- Produces: `class ThetaError(Exception)`; `param_labels(params) -> pytree[str]` ("celo2" for ndim ≥ 2, else "adam"); `make_schedule(lr: float, total_steps: int, warmup_frac: float) -> optax.Schedule`; `load_theta(path: Path, sha256: str) -> dict`; `build_optimizer(cfg: dict, arm: str, lr: float, total_steps: int) -> tuple[optax.GradientTransformation, dict]` (the dict is provenance for `env.json`: arm, lr, theta SHA-256, celo2-optax commit).

- [ ] **Step 1: Write the failing tests**

```python
def test_routing():
    labels = param_labels(init_variables(jax.random.key(0))["params"])
    assert labels["encoder"]["conv1"]["kernel"] == "celo2" and labels["encoder"]["bn1"]["scale"] == "adam"
    assert labels["segmentation_head"]["conv"]["bias"] == "adam"
def test_schedule_shape():
    s = make_schedule(1e-4, 1000, 0.05)
    assert float(s(0)) == 0.0 and abs(float(s(50)) - 1e-4) < 1e-12 and float(s(1000)) == 0.0
def test_theta_hash_refusal(tmp_path):
    (tmp_path / "t.state").write_bytes(b"not theta")
    with pytest.raises(ThetaError, match="sha256"): load_theta(tmp_path / "t.state", "3cc2eb5f" + "0" * 56)
@pytest.mark.parametrize("arm", ["celo2", "adamw"])
def test_three_steps_change_params_and_stay_finite(arm, cfg, tiny_params, tiny_grads):
    tx, prov = build_optimizer(cfg, arm, 1e-3, total_steps=10)
    ...  # 3 updates via optax.apply_updates; assert some leaf changed, all leaves finite, prov["arm"] == arm
def test_weight_decay_reaches_1d_params_in_both_arms(cfg):
    ...  # zero grads after warm-up: a bias of ones shrinks below 1 under both arms
```

`tiny_params` = `init_variables(jax.random.key(0), (64, 64))["params"]` and `tiny_grads` = the same tree filled with 0.01, both defined in `test_optim.py`.

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement `optim.py`** exactly as spec §5 (the completed `celo2_garden/celo2_call.py`; leave that file unchanged). Celo2 arm: `optax.multi_transform({"celo2": chain(scale_by_celo2(theta, orthogonalize=True), add_decayed_weights(wd), scale_by_learning_rate(schedule)), "adam": adamw(lambda s: mult_1d * schedule(s), 0.9, 0.95, weight_decay=wd)}, param_labels)`. AdamW arm: `optax.adamw(schedule, 0.9, 0.999, 1e-8, weight_decay=wd)`.

- [ ] **Step 4: Run the tests.** Expected: PASS.

- [ ] **Step 5: Commit** `optim.py tests/test_optim.py` with `feat(playground): Celo2 and AdamW arms from the celo2_garden snippet`.

### Task 8: Data loader (`data.py`)

**Files:**
- Create: `playground/data.py`
- Modify: `playground/tests/conftest.py` (fixture `tiny_split` = `(images, ids, boxes)`: 5 uint8 images of 96×128, boxes on 4 of them, one image without boxes)
- Test: `playground/tests/test_data.py`

**Interfaces:**
- Consumes: Task 3's output layout.
- Produces: `load_split(data_dir: Path, split: str) -> tuple[np.ndarray, list[str], dict[str, list[dict]]]` (memmap images, ids, boxes); `encode(gray: np.ndarray) -> np.ndarray` (…×H×W×3 float32); `draw_mask(boxes: list[dict], y0: int, x0: int, h: int, w: int) -> np.ndarray` (uint8 {0, 1}); `sample_crop(rng, boxes, img_h, img_w, crop, lesion_prob) -> tuple[int, int]`; `augment(rng, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]`; `class TrainLoader(images, ids, boxes, *, crop, lesion_prob, batch_size, seed)` with `steps_per_epoch: int` and `epoch(e: int) -> Iterator[tuple[np.ndarray, np.ndarray]]` (B×crop×crop×3 float32, B×crop×crop×1 float32); `iter_eval(images, ids, boxes, batch_size) -> Iterator[tuple[list[str], np.ndarray, np.ndarray, int]]` (ids, images, masks, number of real items; last batch padded by repeating its final image).

- [ ] **Step 1: Write the failing tests**

```python
def test_encode_constants():
    out = encode(np.array([[0, 255]], np.uint8))
    np.testing.assert_allclose(out[0, 0], [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225], rtol=1e-6)
def test_lesion_crop_contains_box_centre():
    rng = np.random.default_rng(0); box = {"xmin": 1000, "ymin": 600, "xmax": 1040, "ymax": 640}
    for _ in range(200):
        y0, x0 = sample_crop(rng, [box], 768, 1152, 512, 1.0)
        assert 0 <= x0 <= 640 and 0 <= y0 <= 256 and x0 <= 1020 < x0 + 512 and y0 <= 620 < y0 + 512
def test_no_lesion_falls_back_to_uniform_crop():
    y0, x0 = sample_crop(np.random.default_rng(0), [], 768, 1152, 512, 1.0); assert 0 <= y0 <= 256 and 0 <= x0 <= 640
def test_augment_keeps_mask_binary():
    rng = np.random.default_rng(1); m = np.zeros((512, 512), np.uint8); m[100:200, 100:300] = 1
    for _ in range(20): assert set(np.unique(augment(rng, np.full((512, 512), 128, np.uint8), m)[1])) <= {0, 1}
def test_same_seed_same_batches_different_epoch_differs(tiny_split):
    a, b = TrainLoader(*tiny_split, crop=64, lesion_prob=0.5, batch_size=2, seed=0), TrainLoader(*tiny_split, crop=64, lesion_prob=0.5, batch_size=2, seed=0)
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a.epoch(1), b.epoch(1)))
    assert not np.array_equal(next(a.epoch(1))[0], next(a.epoch(2))[0])
def test_eval_pads_last_batch(tiny_split):                     # 5 images, batch 4
    batches = list(iter_eval(*tiny_split, batch_size=4))
    assert [b[3] for b in batches] == [4, 1] and batches[1][1].shape[0] == 4
```

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement `data.py`** per spec §3 Stage C: RNG `np.random.Generator(np.random.PCG64([seed, epoch]))`; jitter uniform in ±crop//4; `cv2.getRotationMatrix2D(centre, angle∈U(−7,7), scale∈U(0.9,1.1))` + `cv2.warpAffine` (image `INTER_LINEAR`, mask `INTER_NEAREST`, border 0); brightness `img·b`, contrast `(img−mean)·c+mean`, b, c ∈ U(0.8, 1.2); gamma `255·(img/255)^γ`, γ ∈ U(0.8, 1.25); clip to uint8. Prefetch 4 batches in a daemon thread.

- [ ] **Step 4: Run the tests.** Expected: PASS.

- [ ] **Step 5: Commit** `data.py tests/test_data.py` with `feat(playground): seeded crop, augmentation and eval loaders`.

### Task 9: Loss and pixel metrics (`losses.py`, `metrics.py`)

**Files:**
- Create: `playground/losses.py`, `playground/metrics.py`
- Test: `playground/tests/test_losses.py`, `playground/tests/test_metrics_pixel.py`

**Interfaces:**
- Produces: `dice_bce(logits: jax.Array, masks: jax.Array, bce_weight: float, dice_weight: float, smooth: float = 1.0) -> jax.Array`; `pixel_counts(logits: jax.Array, masks: jax.Array, threshold: float) -> jax.Array` (B×4 int32: tp, fp, fn, tn; jit-safe); `summarize_pixels(counts: np.ndarray) -> dict` (keys `dice, iou, precision, recall` for `micro` and `mean`).

- [ ] **Step 1: Write the failing tests**

```python
def test_perfect_logits_give_near_zero_loss():
    m = jnp.zeros((2, 8, 8, 1)).at[:, 2:5, 2:5].set(1.0)
    assert float(dice_bce(jnp.where(m > 0, 50.0, -50.0), m, 1.0, 1.0)) < 1e-3
def test_all_empty_batch_has_zero_dice_term():
    assert float(dice_bce(jnp.full((1, 8, 8, 1), -50.0), jnp.zeros((1, 8, 8, 1)), 0.0, 1.0)) == pytest.approx(0.0, abs=1e-6)
def test_counts_and_conventions():
    c = np.array([[5, 0, 0, 59], [0, 0, 0, 64], [0, 0, 4, 60]])  # perfect, empty-empty, missed lesion
    s = summarize_pixels(c)
    assert s["micro"]["dice"] == pytest.approx(10 / 14)
    assert s["mean"]["dice"] == pytest.approx((1 + 1 + 0) / 3) and s["mean"]["precision"] == pytest.approx(1.0)
    assert s["mean"]["recall"] == pytest.approx((1 + 1 + 0) / 3)
def test_pixel_counts_threshold():
    m = jnp.zeros((1, 2, 2, 1)).at[0, 0, 0].set(1.0)
    assert pixel_counts(jnp.array([[[[2.0], [-2.0]], [[0.1], [-3.0]]]]), m, 0.5).tolist() == [[1, 1, 0, 2]]
```

- [ ] **Step 2: Run to verify they fail**, **implement** (spec §7; Dice over the whole batch; `pixel_counts` compares `logits >= log(t / (1 − t))`), **run again**: PASS.

- [ ] **Step 3: Commit** `losses.py metrics.py tests/test_losses.py tests/test_metrics_pixel.py` with `feat(playground): Dice+BCE loss and pixel metrics`.

### Task 10: Lesion metrics (`metrics.py`)

**Files:**
- Modify: `playground/metrics.py`
- Test: `playground/tests/test_metrics_lesion.py`

**Interfaces:**
- Produces: `components(prob_u8: np.ndarray, threshold: float) -> list[tuple[tuple[int, int, int, int], float]]` (8-connected; box exclusive max; score = peak probability; pixel test `prob_u8 >= ceil(threshold·255)`); `match(preds, gts, iou_thr: float) -> tuple[list[bool], list[bool]]` (per-pred TP flags in descending score, per-GT matched flags); `average_precision(scores: list[float], tp: list[bool], n_gt: int) -> float` (VOC all-points; 0.0 when there are no predictions or no ground truth); `lesion_summary(images: list[tuple[np.ndarray, list[dict]]]) -> tuple[dict, list[dict]]` (summary for IoU 0.3 and 0.5: precision, recall, F1 from components at 0.5, AP from components at 0.05; plus rows for `<split>_lesions.csv`).

- [ ] **Step 1: Write the failing tests**

```python
def test_diagonal_pixels_form_one_component():
    p = np.zeros((4, 4), np.uint8); p[0, 0] = p[1, 1] = 255
    assert components(p, 0.5) == [((0, 0, 2, 2), 1.0)]
def test_each_gt_matched_once():
    tp, matched = match([((0, 0, 10, 10), 0.9), ((0, 0, 10, 10), 0.8)], [(0, 0, 10, 10)], 0.5)
    assert tp == [True, False] and matched == [True]
def test_ap_known_values():
    assert average_precision([0.9, 0.8], [True, False], 1) == pytest.approx(1.0)
    assert average_precision([0.9, 0.8], [False, True], 1) == pytest.approx(0.5)
    assert average_precision([], [], 3) == 0.0
def test_nested_gt_boxes_are_counted_separately():
    _, matched = match([((0, 0, 20, 20), 0.9)], [(0, 0, 20, 20), (5, 5, 10, 10)], 0.3)
    assert matched == [True, False]
```

- [ ] **Step 2: Run to verify they fail**, **implement** (`scipy.ndimage.label` with `np.ones((3, 3))`; greedy by descending score), **run again**: PASS.

- [ ] **Step 3: Commit** `metrics.py tests/test_metrics_lesion.py` with `feat(playground): lesion-level matching and VOC AP`.

### Task 11: Run records (`records.py`)

**Files:**
- Create: `playground/records.py`
- Test: `playground/tests/test_records.py`

**Interfaces:**
- Produces: constants `STEP_COLUMNS`, `EPOCH_COLUMNS`, `INDEX_COLUMNS` (spec §8, in that order); `sha256_file(path: Path) -> str`; `env_info(hashes: dict[str, str], flags: dict, provenance: dict) -> dict`; `class RunDir(path: Path)` with `write_config(src: Path)`, `write_env(info: dict)`, `append_step(row: dict)`, `append_epoch(row: dict)`, `write_json(name: str, obj)`, `mark_done(summary: dict)`, `mark_failed(error: str, context: dict)`, `is_done() -> bool`, `epochs_logged() -> int`; `append_index(results_dir: Path, row: dict) -> None`.

- [ ] **Step 1: Write the failing tests**

```python
def test_csv_header_written_once_and_columns_fixed(tmp_path):
    r = RunDir(tmp_path / "run"); r.append_epoch(dict.fromkeys(EPOCH_COLUMNS, 1)); r.append_epoch(dict.fromkeys(EPOCH_COLUMNS, 2))
    lines = (tmp_path / "run/epochs.csv").read_text().splitlines()
    assert lines[0].split(",") == EPOCH_COLUMNS and len(lines) == 3 and r.epochs_logged() == 2
def test_unknown_column_raises(tmp_path):
    with pytest.raises(KeyError, match="bogus"): RunDir(tmp_path / "r").append_step({**dict.fromkeys(STEP_COLUMNS, 0), "bogus": 1})
def test_index_is_append_only(tmp_path):
    for i in range(2): append_index(tmp_path, dict.fromkeys(INDEX_COLUMNS, i))
    assert len((tmp_path / "index.csv").read_text().splitlines()) == 3
def test_done_and_failed_markers(tmp_path):
    r = RunDir(tmp_path / "r"); assert not r.is_done(); r.mark_done({"best_val_dice": 0.5}); assert r.is_done()
    r2 = RunDir(tmp_path / "r2"); r2.mark_failed("non-finite loss", {"step": 7}); assert json.loads((tmp_path / "r2/FAILED.json").read_text())["context"]["step"] == 7
def test_env_info_has_versions_and_hashes():
    e = env_info({"theta": "abc"}, {"matmul_precision": "highest"}, {"arm": "celo2"})
    assert {"jax", "jaxlib", "flax", "optax"} <= set(e["versions"]) and e["sha256"]["theta"] == "abc"
```

- [ ] **Step 2: Run to verify they fail**, **implement** (`importlib.metadata` for versions, including `celo2-optax`; `jax.devices()` for the device; `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader` when available; `git rev-parse HEAD`), **run again**: PASS.

- [ ] **Step 3: Commit** `records.py tests/test_records.py` with `feat(playground): self-describing run folders and results index`.

### Task 12: Training (`train.py`)

**Files:**
- Create: `playground/train.py`
- Modify: `playground/tests/conftest.py` (fixture `tiny_data_dir`: Task 3 layout with 6 train / 5 val / 5 test images of 96×128, a few boxes, one image without boxes; fixture `cfg_path`: a `tmp_cfg` copy with `pretrained = false`, `crop = 64`, `batch_size = 2`, `eval_batch_size = 4`, `epochs = 2`, `theta` pointing at the real `celo2/theta.state`; fixture `tiny_cfg` = `load_config(cfg_path)`)
- Test: `playground/tests/test_train.py`

**Interfaces:**
- Consumes: everything from Tasks 1, 3–11.
- Produces: `class TrainError(Exception)`; `run(cfg: dict, spec: RunSpec, *, config_path: Path, data_dir: Path, device: str = "gpu") -> Path` (run folder; returns immediately if `DONE.json` exists); `save_checkpoint(path: Path, variables: dict, opt_state, epoch: int) -> None`; `load_checkpoint(path: Path, template: dict) -> dict`; CLI `python train.py --config config.cfg --arm celo2 [--lr 1e-4] [--seed 0] [--data-dir PATH] [--device gpu|cpu]`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.slow
def test_two_epoch_run_writes_every_record(tiny_cfg, tiny_data_dir, cfg_path, tmp_path):
    d = run(tiny_cfg, RunSpec("celo2", 1e-3, 0), config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    for f in ("config.cfg", "env.json", "steps.csv", "epochs.csv", "checkpoint_best", "checkpoint_last", "val_per_image.csv",
              "test_per_image.csv", "val_lesions.csv", "test_lesions.csv", "val_summary.json", "test_summary.json", "DONE.json"):
        assert (d / f).exists(), f
    assert len(list((d / "predictions_test").glob("*.png"))) == 5 and len((tmp_path / "results/index.csv").read_text().splitlines()) == 2
def test_done_run_is_skipped(...):                   # second call returns the same folder without touching epochs.csv (mtime unchanged)
def test_resume_after_interruption(...):             # monkeypatch so epoch 2 raises KeyboardInterrupt; rerun: epochs.csv rows == [1, 2], DONE.json written
def test_resume_refuses_changed_config(...):         # interrupt, edit epochs to 3 in the snapshot source, rerun: TrainError naming "train.epochs"
def test_non_finite_loss_writes_failed(...):         # monkeypatch dice_bce to return nan: TrainError, FAILED.json has step, checkpoint_last kept
def test_gpu_required_unless_cpu(...):               # device="gpu" with only CPU devices: TrainError mentioning "--device cpu"
```

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement `train.py`** per spec §6. `main()` reads the config with `config.py` and sets `XLA_FLAGS=--xla_gpu_deterministic_ops=true` (when `deterministic`) **before importing any module that imports jax**; then `jax.config.update("jax_default_matmul_precision", ...)`. `train_step` is `jax.jit(..., donate_argnums=0)` returning `(state, loss, grad_norm, update_norm)` with `optax.global_norm`; `eval_step(variables, images, masks) -> (probs_u8 B×H×W, counts B×4)`, so per-epoch validation never copies probability maps to the host. Total steps = `epochs × steps_per_epoch`. Checkpoints with `flax.serialization.to_bytes/from_bytes`. Final evaluation: per-image CSV rows from the counts (real items only), lesions from the 8-bit maps (Task 10), PNGs via Pillow, summaries, `append_index`, then `mark_done`.

- [ ] **Step 4: Run the tests.** `.venv/Scripts/python.exe -m pytest tests/test_train.py -v`. Expected: PASS.

- [ ] **Step 5: Commit** `train.py tests/conftest.py tests/test_train.py` with `feat(playground): training loop with resume, failure records and final evaluation`.

### Task 13: Sweep (`sweep.py`)

**Files:**
- Create: `playground/sweep.py`
- Test: `playground/tests/test_sweep.py`

**Interfaces:**
- Consumes: `load_config`, `expand_runs` (Task 1); `train.run` (Task 12).
- Produces: `sweep(config_path: Path, data_dir: Path | None, device: str) -> list[tuple[RunSpec, str]]` (status per run: `"done"`, `"skipped"`, `"failed: <message>"`); CLI `python sweep.py --config config.cfg [--data-dir PATH] [--device gpu|cpu]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_runs_every_spec_and_skips_done(monkeypatch, cfg_path, tiny_data_dir):
    calls = []; monkeypatch.setattr(train, "run", lambda cfg, spec, **kw: calls.append(spec) or Path("x"))
    statuses = sweep(cfg_path, tiny_data_dir, "cpu")
    assert [s.arm for s in calls] == ["celo2", "adamw"] and all(st == "done" for _, st in statuses)
def test_failure_is_reported_and_sweep_continues(monkeypatch, cfg_path, tiny_data_dir):
    def boom(cfg, spec, **kw):
        if spec.arm == "celo2": raise train.TrainError("non-finite loss")
        return Path("x")
    monkeypatch.setattr(train, "run", boom)
    assert [st for _, st in sweep(cfg_path, tiny_data_dir, "cpu")] == ["failed: non-finite loss", "done"]
```

- [ ] **Step 2: Run to verify they fail**, **implement**, **run again**: PASS. (`"skipped"` comes from an existing `DONE.json` in the spec's run folder, checked before calling `run`.)

- [ ] **Step 3: Commit** `sweep.py tests/test_sweep.py` with `feat(playground): sweep over arms, LRs and seeds`.

### Task 14: Optimizer benchmark (`bench_optim.py`)

**Files:**
- Create: `playground/bench_optim.py`
- Test: `playground/tests/test_bench_optim.py`

**Interfaces:**
- Consumes: `init_variables` (Task 4), `build_optimizer` (Task 7).
- Produces: `bench(cfg: dict, arm: str, lr: float, n_warmup: int = 20, n_steps: int = 200) -> dict` (keys `arm, lr, ms_mean, ms_std, peak_mem_mb, device`); CLI appends one row per arm to `results/optim_bench.csv`.

- [ ] **Step 1: Write the failing test**

```python
def test_bench_returns_positive_timing(cfg):
    r = bench(cfg, "adamw", 1e-4, n_warmup=1, n_steps=2)
    assert r["ms_mean"] > 0 and r["arm"] == "adamw" and set(r) == {"arm", "lr", "ms_mean", "ms_std", "peak_mem_mb", "device"}
```

- [ ] **Step 2: Run it to verify it fails**, **implement** (a jitted `tx.update` on random gradients shaped like the real parameters, `block_until_ready` around each timed call; `peak_mem_mb` from `jax.devices()[0].memory_stats()["peak_bytes_in_use"]`, `None` on CPU), **run again**: PASS.

- [ ] **Step 3: Commit** `bench_optim.py tests/test_bench_optim.py` with `feat(playground): time each optimizer's update alone`.

### Task 15: Annotation layers (`viz_layers.py`)

**Files:**
- Create: `playground/viz_layers.py`
- Test: `playground/tests/test_viz_layers.py`

**Interfaces:**
- Consumes: `load_split` (Task 8); a run's `predictions_<split>/` (Task 12).
- Produces: `render(gray: np.ndarray, boxes: list[dict], layers: set[str], pred_u8: np.ndarray | None = None, threshold: float = 0.5) -> PIL.Image.Image` (RGB, same size as `gray`); CLI `python viz_layers.py --split val (--ids ID ... | --sample N --seed S) [--layers fill,outline,labels,pred] [--run RUN_DIR] [--out outputs/layers]`. Colours: ground truth `#F5A623`, prediction `#2EC4B6`, both at 45% opacity.

- [ ] **Step 1: Write the failing tests**

```python
def test_fill_changes_only_pixels_inside_boxes():
    g = np.full((64, 96), 100, np.uint8); img = np.asarray(render(g, [{"box_id": "x_b00", "xmin": 10, "ymin": 10, "xmax": 20, "ymax": 30}], {"fill"}))
    assert (img[0, 0] == 100).all() and not (img[15, 15] == 100).all() and img.shape == (64, 96, 3)
def test_outline_leaves_box_interior_unchanged():
    img = np.asarray(render(np.full((64, 96), 100, np.uint8), [{"box_id": "x_b00", "xmin": 10, "ymin": 10, "xmax": 40, "ymax": 40}], {"outline"}))
    assert (img[25, 25] == 100).all() and not (img[10, 25] == 100).all()
def test_pred_layer_requires_a_prediction():
    with pytest.raises(ValueError, match="--run"): render(np.zeros((32, 32), np.uint8), [], {"pred"})
```

- [ ] **Step 2: Run to verify they fail**, **implement** (Pillow `Image.alpha_composite`; labels with `ImageDraw.text` and the default font, text = the part of `box_id` after `_`; prediction pixels `pred_u8 >= ceil(threshold·255)`), **run again**: PASS.

- [ ] **Step 3: Render a sample** after Task 3: `.venv/Scripts/python.exe viz_layers.py --split val --sample 5 --seed 0 --layers fill,outline,labels`. Expected: 5 PNGs of 1152×768 in `outputs/layers/`; open one and check the boxes sit on the lesions.

- [ ] **Step 4: Commit** `viz_layers.py tests/test_viz_layers.py` with `feat(playground): annotation-layer images for inspection and figures`.

### Task 16: WSL2 environment and the first comparison

**Files:**
- Create: `playground/requirements-jax.txt`

- [ ] **Step 1: The user installs Ubuntu 24.04:** `wsl --install -d Ubuntu-24.04`. Wait for it.

- [ ] **Step 2: GPU venv in WSL:**

```bash
python3.12 -m venv ~/caries-jax/.venv
~/caries-jax/.venv/bin/pip install "jax[cuda13]==0.12.0.1" flax==0.12.12 optax==0.2.8 dm-haiku==0.0.17 "celo2-optax @ git+https://github.com/amoudgl/celo2.git@bb7fd561872f427ce47f97bc97992de009d5b313" safetensors huggingface_hub numpy scipy pillow opencv-python-headless pytest
~/caries-jax/.venv/bin/python -c "import jax; print(jax.devices())"
```

Expected: a `CudaDevice` for the RTX 5070. Then `~/caries-jax/.venv/bin/pip freeze > /mnt/d/projetos/data-segmentation/playground/requirements-jax.txt`.

- [ ] **Step 3: Copy the data:** `mkdir -p ~/caries-jax/data && cp -r /mnt/d/projetos/data-segmentation/data/cariesxrays_jax/. ~/caries-jax/data/ && cp -r /mnt/d/projetos/data-segmentation/data/smp_reference ~/caries-jax/`. Make the parity test read `CARIES_SMP_REFERENCE` when set (one-line change in `tests/test_parity.py`).

- [ ] **Step 4: Full test suite in WSL** (from `/mnt/d/projetos/data-segmentation/playground`): `CARIES_SMP_REFERENCE=~/caries-jax/smp_reference ~/caries-jax/.venv/bin/python -m pytest -v`. Expected: all PASS, parity included and not skipped (`test_env` confirms Celo2 on the GPU stack; on failure, apply the fallback set and re-freeze).

- [ ] **Step 5: Benchmark:** `~/caries-jax/.venv/bin/python bench_optim.py --config config.cfg`. Expected: two rows in `results/optim_bench.csv`.

- [ ] **Step 6: First comparison:** `~/caries-jax/.venv/bin/python sweep.py --config config.cfg --data-dir ~/caries-jax/data`. Expected: `runs/celo2/lr0.0001_seed0/` and `runs/adamw/lr0.0001_seed0/`, each with `DONE.json`, two rows in `results/index.csv`. Note the measured epoch time against the spec's ≈1 GPU-hour estimate per arm.

- [ ] **Step 7: Commit** `requirements-jax.txt tests/test_parity.py results/index.csv results/optim_bench.csv runs/*/*/{config.cfg,env.json,steps.csv,epochs.csv,*_summary.json,*_per_image.csv,*_lesions.csv,DONE.json}` with `feat(playground): first Celo2 vs AdamW comparison`.
