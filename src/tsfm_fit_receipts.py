"""Verify the selected full-weight Chronos-2 model and its training history."""

import hashlib
import json
import math
from pathlib import Path


def fitted_model_receipts(output, checkpoint_dir=None, *, check=False):
    """Link the published forecasts to the validation-selected full-weight checkpoints."""
    import pandas as pd

    path = Path(output) / "full_fit_model_receipts.csv"
    rows = []
    for selection in sorted((Path(output) / "full_fit").glob("*/selection.json")):
        name = selection.parent.name
        selected = json.loads(selection.read_text())
        run = json.loads((Path(output) / f"{name}_chronos2_run.json").read_text())
        chosen = min(selected["validation"], key=lambda r: r["validation_loss"])
        assert chosen["step"] == selected["best_step"]
        assert selected["training_windows"] == run["train_origin_count"]
        assert selected["learning_rate"] == 1e-5
        assert run["adaptation"] == "full_fit"
        assert pd.Timestamp(selected["train_last_interval_start"]) + pd.Timedelta(
            hours=1
        ) < pd.Timestamp(selected["first_validation_purchase"])
        checkpoints = (
            Path(checkpoint_dir) / name if checkpoint_dir else selection.parent
        )
        mode = selected.get("finetune_mode")
        weight_file = (
            "adapter_model.safetensors" if mode == "lora" else "model.safetensors"
        )
        if mode:
            checkpoints = checkpoints / mode
            from .tsfm_chronos import fit_modes

            modes = fit_modes(selected["requested_mode"], selected["training_windows"])
            trials = selected["trials"]
            assert set(trials) == set(modes)
            assert all(
                rows and all(math.isfinite(r["validation_loss"]) for r in rows)
                for rows in trials.values()
            )
            assert mode == min(
                modes, key=lambda m: min(r["validation_loss"] for r in trials[m])
            )
            assert trials[mode] == selected["validation"]
        final = checkpoints / "finetuned-ckpt" / weight_file
        best = checkpoints / f"checkpoint-{chosen['step']}" / weight_file
        if final.is_file() and best.is_file():
            with final.open("rb") as f, best.open("rb") as b:
                fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
                assert fingerprint == hashlib.file_digest(b, "sha256").hexdigest()
        elif check and checkpoint_dir is None:
            # Weight files can be kept on the training machine. The forecast and selection
            # receipts can still be reproduced on a CPU with the portable inputs.
            fingerprint = (
                pd.read_csv(path).set_index("domain").at[name, "checkpoint_sha256"]
            )
        else:
            raise FileNotFoundError(f"Missing selected checkpoint at {checkpoints}")
        assert len(fingerprint) == 64 and fingerprint != run["weight_sha256"]
        rows.append(
            dict(
                domain=name,
                training_windows=selected["training_windows"],
                validation_windows=selected["validation_windows"],
                optimizer_steps=selected["actual_steps"],
                best_step=chosen["step"],
                best_validation_loss=chosen["validation_loss"],
                learning_rate=selected["learning_rate"],
                batch_size=selected["batch_size"],
                bfloat16_training=selected["bfloat16"],
                peak_cuda_gib=run["peak_device_bytes"] / 2**30,
                checkpoint_sha256=fingerprint,
            )
        )
        if mode:
            prediction = Path(output) / "multiscale_predictions" / f"{name}.parquet"
            with prediction.open("rb") as f:
                rows[-1].update(
                    finetune_mode=mode,
                    prediction_sha256=hashlib.file_digest(f, "sha256").hexdigest(),
                )
    expected = {
        r["domain"]
        for meta in Path(output).glob("*_chronos2_run.json")
        if (r := json.loads(meta.read_text()))["adaptation"] == "full_fit"
    }
    if {r["domain"] for r in rows} != expected:
        raise ValueError("Missing or stale full-fit selections")
    if rows:
        frame = pd.DataFrame(rows)
        if check:
            pd.testing.assert_frame_equal(
                frame, pd.read_csv(path), rtol=1e-12, atol=1e-12
            )
        else:
            frame.to_csv(path, index=False)
