"""The meta-training and evaluation commands are the study's (those of Quant-ELO-Celo2), with only the
declared differences: the launcher script, the optimizer class, and the names of the run and the project."""

import py_compile
import subprocess
from pathlib import Path

STUDY = Path(__file__).resolve().parents[3] / "metatrain"  # the study's scripts, read-only
OURS = Path(__file__).resolve().parents[1] / "metatrain"


def command(path: Path) -> str:
    """The lines from ``cd "$ELO_DIR"`` to the end of the script, without the ``# ours`` markers."""
    text = path.read_text()
    text = text[text.index('cd "$ELO_DIR"') :]
    return "\n".join(line.split("  # ours")[0].rstrip() for line in text.splitlines())


def test_meta_training_command_is_the_study_command_with_the_declared_differences():
    want = (
        command(STUDY / "run_quant.sh")
        .replace("main_quant.py", "main_amp.py")
        .replace("Quant_ELO_Celo2LOpt", "Quant_Amp_ELO_Celo2LOpt")
    )
    assert command(OURS / "run_amp.sh") == want


def test_evaluation_command_is_the_study_command_with_the_declared_differences():
    want = (
        command(STUDY / "eval_checkpoint.sh")
        .replace("main_quant.py", "main_amp.py")
        .replace('class_="$CLASS"', "class_=Quant_Amp_ELO_Celo2LOpt")
        .replace("quant-elo-celo2-eval", "quant-amp-elo-celo2-eval")
    )
    assert command(OURS / "eval_checkpoint.sh") == want


def test_default_run_name_and_home_are_this_test_s_own():
    assert 'NAME="${2:-quant_amp_elo_celo2}"' in (OURS / "run_amp.sh").read_text()
    env = (OURS / "env.sh").read_text()
    assert "segstudy/metatrain-amp" in env and 'ELO_DIR="$BASE_HOME/ELO"' in env


def test_scripts_parse():
    shells = sorted(OURS.glob("*.sh"))
    pythons = sorted(OURS.glob("*.py"))
    assert {p.name for p in shells} >= {"env.sh", "setup.sh", "run_amp.sh", "eval_checkpoint.sh", "eval_all.sh"}
    assert {p.name for p in pythons} >= {"amp_lopt.py", "main_amp.py", "export_theta.py"}
    for path in shells:
        subprocess.run(["bash", "-n", str(path)], check=True)
    for path in pythons:
        py_compile.compile(str(path), doraise=True)
