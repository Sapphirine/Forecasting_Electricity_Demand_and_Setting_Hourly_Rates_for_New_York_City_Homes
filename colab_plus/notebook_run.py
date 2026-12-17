"""Local notebook commands for a pre-existing runtime. No provisioning or uploads."""

from dataclasses import dataclass
from pathlib import Path
import os
import shlex
import subprocess
import sys
import tempfile

from .run_all_l4 import EXPERIMENTS

ROOT = Path(__file__).resolve().parents[1]
REPLAY = {
    "A": ("-m", "src.tsfm_benchmark", "--check"),
    "B": ("-m", "src.multizone_nyiso", "--check"),
    "C": ("-m", "src.physical_thermal_mpc", "--check", "--device", "cpu"),
    "D": ("scripts/archived_tariff.py", "citywide", "--check", "--device", "cpu"),
    "D-groups": ("scripts/archived_tariff.py", "groups", "--check", "--device", "cpu"),
    "E": ("-m", "src.evidence_verifier_benchmark", "--check"),
}


@dataclass(frozen=True)
class Command:
    args: tuple[str, ...]

    def run(self, timeout):
        cmd = [sys.executable, *self.args]
        env = {
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONNOUSERSITE": "1",
        }
        env.pop("PYTHONPATH", None)
        if "cuda" not in self.args:
            env["CUDA_VISIBLE_DEVICES"] = ""
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout, check=True)


def check(name):
    """Rescore the original supplied results without writing into outputs."""
    if not __debug__:
        raise ValueError("Enable Python assertions for the replay")
    Command(REPLAY[name]).run(timeout=3600)


def plan(name, folder, *, device, pilot):
    if device not in ("cpu", "cuda") or name not in EXPERIMENTS:
        raise ValueError("Expected a device and one experiment A to E")
    if device == "cpu" and name == "E":
        raise ValueError("Fresh evidence-model inference requires CUDA")
    path = "colab_plus/" + EXPERIMENTS[name]
    command = (path, "--device", device, "--output", str(folder.resolve()))
    if pilot:
        return [Command(command + ("--smoke",))]
    # The check uses the exact same selection directory, including the
    # downstream tariff_economics folder written by the D wrapper.
    return [Command(command), Command(command + ("--check",))]


def experiment(name, *, device="cuda", pilot=True, timeout=5400):
    """Create a separate destination for each invocation, including re-run cells."""
    if not __debug__:
        raise ValueError("Enable Python assertions for the experiment")
    if not 1 <= timeout <= 21600:
        raise ValueError(
            "Specify a positive time limit of at most six hours per command"
        )
    if name not in EXPERIMENTS:
        raise ValueError("Choose one experiment A to E")
    parent = ROOT / "build" / "notebook"
    if parent.resolve() != parent:
        raise ValueError("Refusing to write through a linked directory")
    parent.mkdir(exist_ok=True, parents=True)
    mode = "pilot" if pilot else "full"
    folder = Path(tempfile.mkdtemp(prefix=f"e6893-{name}-{mode}-", dir=parent))
    print(f"Experiment {name}, {mode}, output {folder.relative_to(ROOT)}", flush=True)
    for command in plan(name, folder, device=device, pilot=pilot):
        command.run(timeout)
    return folder
