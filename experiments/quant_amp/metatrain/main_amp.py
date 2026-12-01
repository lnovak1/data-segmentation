"""Run the ELO authors' ``src/main.py`` with ``Quant_Amp_ELO_Celo2LOpt`` available and every checkpoint kept.

Usage (from the ELO checkout, in this test's environment; ``run_amp.sh`` does this)::

    python <repo>/experiments/quant_amp/metatrain/main_amp.py <the arguments of src/main.py>

This is the study's ``metatrain/main_quant.py`` with another optimizer class. The two other things it adds to
the unmodified ELO checkout, the checkpoints kept on disk and the loss curve as a text file, are imported from
that file, not copied: they are the same code that served Quant-ELO-Celo2.
"""

from __future__ import annotations

import functools
import os
import runpy
import sys
from pathlib import Path

import wrapt

HERE = Path(__file__).resolve().parent
STUDY_METATRAIN = HERE.parents[2] / "metatrain"  # the study's scripts, read only
sys.path.insert(0, str(STUDY_METATRAIN))

from main_quant import _keep_checkpoints, _record_metrics  # noqa: E402  (needs the path above)


def _register_optimizer(module) -> None:
    """Wrap ``build_learned_optimizer`` in a module that holds it so that the new class can be built by name."""
    original = module.build_learned_optimizer
    if getattr(original, "_knows_amp", False):
        return

    @functools.wraps(original)
    def build_learned_optimizer(args):
        from amp_lopt import NAME, Quant_Amp_ELO_Celo2LOpt

        if args.learned_optimizer_args["class_"].lower() == NAME.lower():
            return Quant_Amp_ELO_Celo2LOpt(**args.learned_optimizer_args["kwargs"])
        return original(args)

    build_learned_optimizer._knows_amp = True
    module.build_learned_optimizer = build_learned_optimizer


def main() -> None:
    elo = Path(os.environ.get("ELO_DIR", Path.cwd())).resolve()
    script = elo / "src" / "main.py"
    if not script.is_file():
        raise SystemExit(f"{script} not found: run from the ELO checkout or set ELO_DIR")
    # `python src/main.py` puts src/ first on the path; this folder follows it so that `amp_lopt` is found.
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
