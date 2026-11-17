"""Run the ELO authors' ``src/main.py`` with ``Quant_ELO_Celo2LOpt`` available and every checkpoint kept.

Usage (from the ELO checkout, in its environment; ``run_quant.sh`` does this)::

    python <repo>/metatrain/main_quant.py <the arguments of src/main.py>

The ELO checkout is used as its authors published it. Two things it cannot do from the command line are added
here, from outside, the moment the module concerned is imported (``wrapt`` post-import hooks, so the import
order of ``main.py``, which is deliberate, is not disturbed):

1. **A new optimizer class.** ``learned_optimizers.build_learned_optimizer`` chooses the class from a fixed
   table. It is wrapped so that ``learned_optimizer_args.class_ = "Quant_ELO_Celo2LOpt"`` builds
   ``quant_lopt.Quant_ELO_Celo2LOpt``; every other name goes to the original function.
2. **Checkpoints that stay on disk.** ``helpers.save_checkpoint`` writes ``global_step<N>.pickle`` every
   ``save_iter`` outer steps and then deletes the previous one, because the authors keep theirs on Weights &
   Biases. This study runs offline, so ``save_checkpoint`` is wrapped to copy each file it writes into a
   ``kept/`` folder beside it. The files are a few kilobytes each. The average of the last ones (outer steps
   97,500 to 100,000) is what the study uses, as the authors do.
3. **The loss curve as a text file.** Offline, W&B keeps the logged metrics in a binary file that only its
   own service reads. With ``METRICS_FILE`` set, every row a run logs (the meta-training loss, the learning
   rate, timings) is also appended to that file as JSON lines.
"""

from __future__ import annotations

import functools
import json
import os
import runpy
import shutil
import sys
from pathlib import Path

import wrapt

HERE = Path(__file__).resolve().parent


def _register_optimizer(module) -> None:
    """Wrap ``build_learned_optimizer`` in a module that holds it (the package, or one that imported it)."""
    original = module.build_learned_optimizer
    if getattr(original, "_knows_quant", False):
        return

    @functools.wraps(original)
    def build_learned_optimizer(args):
        from quant_lopt import NAME, Quant_ELO_Celo2LOpt

        if args.learned_optimizer_args["class_"].lower() == NAME.lower():
            return Quant_ELO_Celo2LOpt(**args.learned_optimizer_args["kwargs"])
        return original(args)

    build_learned_optimizer._knows_quant = True
    module.build_learned_optimizer = build_learned_optimizer


def _keep_checkpoints(module) -> None:
    """Wrap ``save_checkpoint`` in a module that holds it so that every ``.pickle`` it writes is also kept."""
    original = module.save_checkpoint
    if getattr(original, "_keeps", False):
        return

    @functools.wraps(original)
    def save_checkpoint(*args, **kwargs):
        path = original(*args, **kwargs)
        if path is not None:  # only rank 0 writes the pickle
            kept = Path(path).parent / "kept"
            kept.mkdir(exist_ok=True)
            shutil.copy2(path, kept / Path(path).name)
        return path

    save_checkpoint._keeps = True
    module.save_checkpoint = save_checkpoint


def _record_metrics() -> None:
    """Make every W&B run also append what it logs to ``$METRICS_FILE`` (JSON lines), when that is set."""
    target = os.environ.get("METRICS_FILE")
    if not target:
        return
    import wandb

    original_init = wandb.init

    @functools.wraps(original_init)
    def init(*args, **kwargs):
        run = original_init(*args, **kwargs)
        original_log = run.log

        def log(data, *log_args, **log_kwargs):
            row = {"step": log_kwargs.get("step")}
            for key, value in data.items():
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    continue  # histograms and other non-scalars stay in W&B's own file
            with open(target, "a") as f:
                f.write(json.dumps(row) + "\n")
            return original_log(data, *log_args, **log_kwargs)

        run.log = log
        return run

    wandb.init = init


def main() -> None:
    elo = Path(os.environ.get("ELO_DIR", Path.cwd())).resolve()
    script = elo / "src" / "main.py"
    if not script.is_file():
        raise SystemExit(f"{script} not found: run from the ELO checkout or set ELO_DIR")
    # `python src/main.py` puts src/ first on the path; this folder follows it so that `quant_lopt` is found.
    sys.path[:0] = [str(elo / "src"), str(HERE)]
    # `from x import f` copies f into the importing module, so each module that holds a copy is wrapped.
    wrapt.register_post_import_hook(_register_optimizer, "learned_optimizers")
    wrapt.register_post_import_hook(_register_optimizer, "meta_trainer_builder")
    wrapt.register_post_import_hook(_keep_checkpoints, "helpers")
    wrapt.register_post_import_hook(_keep_checkpoints, "meta_train")
    _record_metrics()
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
