"""Run the multiscale Chronos-2 benchmark, optionally fine-tuning full weights on an L4."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class OriginWindows:
    """Lazy Chronos training records. Materialize only the orders in each batch."""

    def __init__(self, dataset, jobs, context_length):
        self.dataset, self.jobs, self.context_length = dataset, jobs, context_length
        if not len(self):
            raise ValueError(f"No admissible {dataset.name} fitting windows")

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, index):
        history, past, future, truth, offsets = self.dataset.window(
            self.jobs[index], self.context_length
        )
        masked = np.full_like(truth, np.nan)
        masked[offsets] = truth[offsets]
        # Chronos draws training labels from the tail of 'context'. Setting
        # min_past to the exact history length fixes its random training split.
        data = np.column_stack((np.r_[history, masked], np.concatenate((past, future))))
        return dict(
            context=torch.from_numpy(data.T.copy()),
            future_covariates=torch.full((3, len(truth)), torch.nan),
            n_targets=1,
            n_covariates=2,
            n_future_covariates=2,
        )


def full_fitter(
    output, steps, fit_batch_size, patience, checkpoint_dir=None, finetune_mode="full"
):
    from transformers import EarlyStoppingCallback, TrainerCallback

    def fit_mode(pipe, dataset, train_jobs, validation_jobs, context_length, mode):
        if not all(j.period == "train" for j in train_jobs) or not all(
            j.period == "validation" for j in validation_jobs
        ):
            raise ValueError(
                "Fine-tuning requires disjoint training and validation origins"
            )
        latest_train = max(dataset.index[j.delivery[-1]] for j in train_jobs)
        first_validation = min(j.cutoff for j in validation_jobs)
        first_test = min(j.cutoff for j in dataset.jobs["test"])
        import pandas as pd

        if (
            latest_train + pd.Timedelta(hours=1) >= first_validation
            or max(dataset.index[j.delivery[-1]] for j in validation_jobs)
            + pd.Timedelta(hours=1)
            >= first_test
        ):
            raise ValueError("A fitting label was unsettled at the next split")
        # Balanced, deterministic validation coverage across each meter/scale and season.
        selected = []
        for ordinal in sorted({j.series for j in validation_jobs}):
            group = [j for j in validation_jobs if j.series == ordinal]
            selected.extend(
                group[i]
                for i in np.linspace(0, len(group) - 1, min(32, len(group)), dtype=int)
            )
        training = OriginWindows(dataset, train_jobs, context_length)
        validation = list(OriginWindows(dataset, selected, context_length))
        horizon = training[0]["context"].shape[1] - context_length
        folder = Path(output) / "full_fit" / dataset.name
        folder.mkdir(parents=True, exist_ok=True)
        checkpoints = Path(checkpoint_dir) / dataset.name if checkpoint_dir else folder
        checkpoints = checkpoints / mode
        history = []

        class RecordValidation(TrainerCallback):
            def on_evaluate(self, args, state, control, metrics=None, **kwargs):
                history.append(
                    dict(
                        step=state.global_step,
                        validation_loss=float(metrics["eval_loss"]),
                    )
                )

        evaluate_every = max(1, min(50, steps // 5))
        on_cuda = str(pipe.model.device).startswith("cuda")
        if on_cuda and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Full GPU fine-tuning requires bfloat16 support.")
        if mode == "lora":
            from importlib import import_module

            # Chronos silently falls back to full training without this dependency.
            import_module("peft")
        trained = pipe.fit(
            training,
            prediction_length=horizon,
            validation_inputs=validation,
            finetune_mode=mode,
            learning_rate=1e-5,
            context_length=context_length,
            min_past=context_length,
            num_steps=steps,
            batch_size=fit_batch_size,
            output_dir=checkpoints,
            eval_steps=evaluate_every,
            save_steps=evaluate_every,
            bf16=on_cuda,
            tf32=False,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=patience),
                RecordValidation(),
            ],
            seed=6893,
            data_seed=6893,
            report_to="none",
            logging_steps=evaluate_every,
        )
        if not history or not all(np.isfinite(r["validation_loss"]) for r in history):
            raise ValueError("Fine-tuning validation loss is missing or non-finite")
        meta = dict(
            finetune_mode=mode,
            training_windows=len(training),
            validation_windows=len(validation),
            max_steps=steps,
            train_last_interval_start=str(latest_train),
            first_validation_purchase=str(first_validation),
            first_test_purchase=str(first_test),
            learning_rate=1e-5,
            bfloat16=on_cuda,
            validation=history,
            best_step=min(history, key=lambda r: r["validation_loss"])["step"],
            patience=patience,
            batch_size=fit_batch_size,
            actual_steps=history[-1]["step"],
            stopping_reason="step_cap"
            if history[-1]["step"] == steps
            else "early_stopping",
            # Each origin contributes a target and two issued covariates. The
            # Chronos sampler preserves complete origins when filling its batch.
            origins_per_optimizer_step=(fit_batch_size + 2) // 3,
            train_origin_fixed_by_min_past=context_length,
        )
        return trained, meta

    def fit(pipe, dataset, train_jobs, validation_jobs, batch_size, context_length):
        from src.tsfm_chronos import fit_modes

        modes = fit_modes(finetune_mode, len(train_jobs))
        best_loss = np.inf
        trials = {}
        for mode in modes:
            candidate, meta = fit_mode(
                pipe, dataset, train_jobs, validation_jobs, context_length, mode
            )
            trials[mode] = meta["validation"]
            loss = min(r["validation_loss"] for r in meta["validation"])
            if loss < best_loss:
                winner, selected, best_loss = candidate, meta, loss
            del candidate
        folder = Path(output) / "full_fit" / dataset.name
        selected.update(requested_mode=finetune_mode, trials=trials)
        (folder / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
        return winner

    return fit


def main():
    from src.tsfm_fit_receipts import fitted_model_receipts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--output", type=Path, help="Override the study output directory"
    )
    parser.add_argument("--adaptation", choices=["head", "full"], default="head")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Store large trainer checkpoints separately from the portable score ledgers",
    )
    parser.add_argument(
        "--finetune-mode",
        choices=("full", "lora", "auto"),
        help="Fine-tune full weights, LoRA, or select on pre-test validation",
    )
    parser.add_argument("--fit-steps", type=int, default=500)
    parser.add_argument(
        "--fit-batch-size",
        type=int,
        default=48,
        help="Total target and covariate rows per training batch",
    )
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--context-length", type=int, default=192)
    parser.add_argument(
        "--model-path", help="Local copy of the pinned Chronos-2 checkpoint"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.finetune_mode:
        args.adaptation = "full"
    output = args.output
    if output is None:
        output = ROOT / "outputs/colab_plus/expA_chronos2"
        if args.adaptation == "full":
            output = output / "full_finetune"
    if args.smoke:
        output = output / "smoke"
    scope = (
        [output / "multiscale_predictions/residential.parquet"] if args.smoke else None
    )
    if args.check:
        if args.smoke:
            from src.tsfm_calibration import check

            check(output, scope)
        else:
            from src.tsfm_benchmark import check

            check(output)
        fitted_model_receipts(output, args.checkpoint_dir, check=True)
        return
    if (
        min(
            args.fit_steps,
            args.fit_batch_size,
            args.early_stopping_patience,
            args.batch_size,
            args.context_length,
        )
        < 1
    ):
        parser.error("Batch sizes, steps, context and patience must be positive")
    from src.tsfm_chronos import run

    run(
        output=output,
        device=args.device,
        batch_size=args.batch_size,
        context_length=args.context_length,
        adaptation=args.adaptation,
        finetune_mode=(args.finetune_mode or "full")
        if args.adaptation == "full"
        else None,
        fit_steps=args.fit_steps,
        fit_batch_size=args.fit_batch_size,
        early_stopping_patience=args.early_stopping_patience,
        checkpoint_dir=args.checkpoint_dir,
        model_path=args.model_path,
        domains=["residential"] if args.smoke else None,
    )
    from src.tsfm_calibration import publish

    publish(output, scope)
    fitted_model_receipts(output, args.checkpoint_dir)
    if args.finetune_mode and not args.smoke:
        from src.mfred_hierarchy import OUT, reconcile_chronos

        reconcile_chronos(
            output / "multiscale_predictions/mfred.parquet",
            OUT,
            output / "chronos2_mint",
        )


if __name__ == "__main__":
    main()
