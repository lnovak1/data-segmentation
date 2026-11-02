"""Do the tests notice broken code? Behind docs/findings/2026-11-02-*.md.

Each break is made in a temporary copy of the code, and the group's tests run on that copy. A break must make a
test fail; "SURVIVED" means none did. The tests must first pass on an unbroken copy, or every "caught" would be
meaningless. The real files are never touched.

Usage, from playground/:
    JAX_PLATFORMS=cpu python -m analysis.mutation_check standalone
    JAX_PLATFORMS=cpu python -m analysis.mutation_check recovery
"""
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
WORKERS = 4
ADAMW, CELO2 = "celo2_garden/adamw_standalone.py", "celo2_garden/celo2_standalone.py"
BOTH = (ADAMW, CELO2)
RECORDS, TRAIN, CONFIG = ("records.py",), ("train.py",), ("config.py",)

# (what breaks, the text it replaces, the broken text, which files)
STANDALONE = [
    ("dropout not scaled up", "x / keep, 0.0", "x, 0.0", BOTH),
    ("dropout keeps the wrong share", "keep = 1 - rate", "keep = rate + 1e-9", BOTH),
    ("dropout left on in evaluation", "(predict(params, x) - y) ** 2",
     "(predict(params, x, 0.5, jax.random.PRNGKey(0)) - y) ** 2", BOTH),
    ("dropout never reaches training", "predict(params, x, dropout_rate, key) - y", "predict(params, x) - y", BOTH),
    ("same dropout masks every step", "key = jax.random.fold_in(key_dropout, step)", "key = key_dropout", BOTH),
    ("a tie counts as an improvement", "if val_loss < best_val_loss:", "if val_loss <= best_val_loss:", BOTH),
    ("patience off by one", "step - best_step >= patience", "step - best_step > patience", BOTH),
    ("patience 0 stops at once", "if patience > 0 and step - best_step", "if step - best_step", BOTH),
    ("early stopping never fires", "if patience > 0 and step - best_step >= patience:", "if False:", BOTH),
    ("returns the last weights", '"params": best_params', '"params": params', BOTH),
    ("non-finite guard removed", "if not math.isfinite(train_loss):", "if False:", BOTH),
    ("seed ignored", "jax.random.split(jax.random.PRNGKey(seed))", "jax.random.split(jax.random.PRNGKey(0))", BOTH),
    ("validation overlaps training", '"val": (x[N_TRAIN:val_end], y[N_TRAIN:val_end])',
     '"val": (x[:val_end], y[:val_end])', BOTH),
    ("early stopping watches training data", "float(evaluate(params, val))", "float(evaluate(params, train))", BOTH),
    ("--dropout ignored", "args.total_steps, args.dropout, args.patience", "args.total_steps, 0.0, args.patience",
     BOTH),
    ("--patience ignored", "args.dropout, args.patience, args.seed", "args.dropout, 0, args.seed", BOTH),
    ("--seed ignored", "args.patience, args.seed)", "args.patience, 0)", BOTH),
    ("--lr ignored", 'fit(data["train"], data["val"], args.lr,', 'fit(data["train"], data["val"], LR,', BOTH),
    ("test_loss scores validation data", 'evaluate(run["params"], data["test"])',
     'evaluate(run["params"], data["val"])', BOTH),
    ("dropout rate check removed", "if not 0 <= args.dropout < 1:", "if False:", BOTH),
    ("one file drifts: noise", "NOISE = 1.0", "NOISE = 0.9", (CELO2,)),
    ("one file drifts: dropout", "keep = 1 - rate", "keep = 1 - rate / 2", (CELO2,)),
    ("one file drifts: first weights", "jnp.sqrt(2 / N_FEATURES)", "jnp.sqrt(1 / N_FEATURES)", (CELO2,)),
    ("axes swapped in v_row", "jnp.mean(g_sqr, axis=largest)", "jnp.mean(g_sqr, axis=second)", (CELO2,)),
    ("axes swapped in adafactor", "jnp.expand_dims(row_factor, largest)", "jnp.expand_dims(row_factor, second)",
     (CELO2,)),
]
RECOVERY = [
    ("data not forced to disk before the rename", "    _fsync(tmp)\n", "", RECORDS),
    ("folder not forced to disk after the rename", "    _fsync(Path(path).parent)\n", "", RECORDS),
    ("rows not forced to disk before the checkpoint", "        rd.sync_records()\n", "", TRAIN),
    ("a CSV is rewritten in place", 'tmp = path.with_name(path.name + ".tmp")\n    with tmp.open("w"',
     'tmp = path\n    with tmp.open("w"', RECORDS),
    ("JSON is written in place", 'tmp = self.path / f"{name}.tmp"', "tmp = self.path / name", RECORDS),
    ("checkpoints skip the durable rename", 'replace_durably(tmp, path / "state.msgpack")',
     'os.replace(tmp, path / "state.msgpack")', TRAIN),
    ("torn rows are kept", 'if r[columns[-1]] is not None and int(r["epoch"]) <= last_epoch',
     'if int(r["epoch"] or 0) <= last_epoch', TRAIN),
    ("rows of an unfinished epoch are kept", ' and int(r["epoch"]) <= last_epoch', "", TRAIN),
    ("a damaged checkpoint gives a raw error", "except ValueError as e:  # what msgpack raises",
     "except KeyError as e:  # what msgpack raises", TRAIN),
    ("the error does not name the backup", 'restore = f"; replace {rd.path} with its backup, {copy}" if copy else ""',
     'restore = ""', TRAIN),
    ("the backup copies checkpoints before records", '{"checkpoint_last": 1, "checkpoint_best": 2}',
     '{"checkpoint_last": -2, "checkpoint_best": -1}', RECORDS),
    ("the backup copies best before last", '{"checkpoint_last": 1, "checkpoint_best": 2}',
     '{"checkpoint_last": 2, "checkpoint_best": 1}', RECORDS),
    ("the backup copies half-written files", ' and p.suffix != ".tmp"', "", RECORDS),
    ("the backup copies everything every time", "if dst.exists() and dst.stat().st_mtime_ns >= src.stat().st_mtime_ns:",
     "if False:", RECORDS),
    ("the backup never refreshes a file", "if dst.exists() and dst.stat().st_mtime_ns >= src.stat().st_mtime_ns:",
     "if dst.exists():", RECORDS),
    ("backup files may land partly written", "        replace_durably(tmp, dst)\n", "        os.replace(tmp, dst)\n",
     RECORDS),
    ("no backup after an epoch", "epoch)\n        _back_up(rd, cfg, spec)\n", "epoch)\n", TRAIN),
    ("no backup at the end", '"test": results["test"]})\n    _back_up(rd, cfg, spec)\n',
     '"test": results["test"]})\n', TRAIN),
    ("a missing backup disk is recreated", 'if not cfg["run"]["backup_dir"].is_dir():', "if False:", TRAIN),
    ("a run starts without its backup disk", "if backup is not None and not backup.is_dir():", "if False:", TRAIN),
    ("losing the backup disk stops training", '    except OSError as e:\n        print(f"WARNING',
     '    except KeyError as e:\n        print(f"WARNING', TRAIN),
    ("old run folders become unreadable", 'if key not in parser[section] and kind != "optional_path"',
     "if key not in parser[section]", CONFIG),
    ("the backup path counts as a run setting", 'if kind in ("path", "optional_path")', 'if kind == "path"', CONFIG),
]
GROUPS = {"standalone": (["tests/test_standalone.py"], STANDALONE),
          "recovery": (["tests/test_config.py", "tests/test_records.py", "tests/test_train.py"], RECOVERY)}


def copy_project() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="mutations_"))
    for path in SRC.glob("*.py"):
        shutil.copy(path, tmp)
    for name in ("config.cfg", "pytest.ini"):
        shutil.copy(SRC / name, tmp)
    for name in ("tests", "celo2", "celo2_garden"):
        shutil.copytree(SRC / name, tmp / name, ignore=shutil.ignore_patterns("__pycache__"))
    for snapshot in SRC.glob("runs/*/*/config.cfg"):  # a test reads these
        target = tmp / snapshot.relative_to(SRC)
        target.parent.mkdir(parents=True)
        shutil.copy(snapshot, target)
    return tmp


def first_failure(tests: list[str], mutation: tuple | None) -> str | None:
    """The first test to fail on a copy with this break, or ``None`` if every test passes."""
    tmp = copy_project()
    if mutation is not None:
        name, old, new, files = mutation
        for file in files:
            text = (tmp / file).read_text(encoding="utf-8")
            if old not in text:
                raise SystemExit(f"{name}: the text to break is not in {file}")
            (tmp / file).write_text(text.replace(old, new), encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "pytest", *tests, "-q", "-x", "--tb=no", "-p", "no:cacheprovider"],
                            cwd=tmp, capture_output=True, text=True, env=os.environ)
    shutil.rmtree(tmp)
    failed = [line.split("::")[1].split(" ")[0] for line in result.stdout.splitlines() if line.startswith("FAILED")]
    if result.returncode != 0 and not failed:
        raise SystemExit(f"pytest could not run:\n{result.stdout[-2000:]}")
    return failed[0] if failed else None


def main(group: str) -> None:
    tests, mutations = GROUPS[group]
    control = first_failure(tests, None)
    if control is not None:
        raise SystemExit(f"the tests fail on unbroken code ({control}), so this check would prove nothing")
    print("control: every test passes on the unbroken copy", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda m: first_failure(tests, m), mutations))
    for (name, *_), failed in zip(mutations, results):
        print(f"{'caught  ' if failed else 'SURVIVED'}  {name}" + (f"   <- {failed}" if failed else ""))
    print(f"{sum(map(bool, results))} of {len(mutations)} caught")


if __name__ == "__main__":
    main(sys.argv[1])
