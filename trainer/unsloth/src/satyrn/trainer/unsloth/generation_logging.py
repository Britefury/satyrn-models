"""Log the student's generated completions to MLflow during SDFT training.

transformers must be imported after unsloth patches it, so the callback class is built by
`make_generation_logging_callback` rather than defined at module level.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Literal

import mlflow
import pandas as pd

if TYPE_CHECKING:
    from transformers import TrainerCallback

logger = logging.getLogger(__name__)


def _row_to_ids(row: Any) -> list[int]:
    """Return a token row (tensor or list) as a plain list of ints."""
    return [int(token) for token in row]


def make_generation_logging_callback(
    every: int = 1,
    max_samples: int | None = 8,
    keys: list[str] | None = None,
    format: Literal["json", "table", "dataset"] = "json",
) -> TrainerCallback:
    """Build a callback that logs the student's SDFT rollouts to the active MLflow run.

    SDFTTrainer dispatches `on_self_distillation_batch_prepared` with the padded prompt and completion token
    tensors right after every fresh rollout, on both the transformers and vLLM generation paths. Each logged
    batch goes to the active run — the nested sdft run when the callback fires inside its `mlflow.start_run`
    block — under `generations/<mode>_step_<global_step>.json` (eval batches append a batch counter to the
    name, because the global step does not advance during an eval).

    Every sample is a dict of `{"prompt", "completion", ...}`; `keys` selects source-dataset columns to copy
    into each sample (empty logs only prompt and completion). To reach the callback, the keys must stay in the
    dataset, which `attach_to_trainer` arranges by capturing the rows of each generation batch. `every` logs
    only every Nth generation batch; `max_samples` caps the samples per logged batch, None logs the whole
    batch. `format` picks the MLflow rendering: "json" writes the raw JSON artifact, "table" logs the batch as
    an MLflow table (interactive table in the run UI, same per-step artifact names), "dataset" logs it as an
    MLflow dataset input named "sdft_generations" (Datasets viewer in the UI, one version per batch, step in
    the input tags).
    """
    from transformers import TrainerCallback

    class GenerationLoggingCallback(TrainerCallback):
        def __init__(self) -> None:
            self._every = every
            self._max_samples = max_samples
            self._keys = list(keys) if keys else []
            self._format = format
            self._rows: list[dict[str, Any]] | None = None
            self._completion_ids_list: list[list[int]] | None = None
            self._eval_batches = 0

        def attach_to_trainer(self, trainer: Any) -> None:
            """Wrap trainer.sample_rollouts to capture each generation batch's source rows and completion ids.

            The callback event payload carries only padded tensors; the raw rows (holding the configured source
            keys) and the exact unpadded completion ids come from the inputs and batch sample_rollouts sees.
            Rows, completion ids, and prompt ids are all in the same order, so they align sample by sample.
            """
            original = trainer.sample_rollouts

            def sample_rollouts_and_capture(inputs: list[dict[str, Any]]) -> Any:
                batch = original(inputs)
                self._rows = list(inputs)
                self._completion_ids_list = trainer._get_completion_ids_list(batch)
                return batch

            trainer.sample_rollouts = sample_rollouts_and_capture

        def on_self_distillation_batch_prepared(
            self,
            args: Any,
            state: Any,
            control: Any,
            model: Any,
            processing_class: Any,
            prompt_ids: Any,
            completion_ids: Any,
            **kwargs: Any,
        ) -> None:
            if not state.is_world_process_zero or state.global_step % self._every != 0:
                return
            pad_id = processing_class.pad_token_id
            prompt_texts = [processing_class.decode(_row_to_ids(row), skip_special_tokens=True) for row in prompt_ids]
            if self._completion_ids_list is not None:
                completion_texts = [
                    processing_class.decode(ids, skip_special_tokens=True) for ids in self._completion_ids_list
                ]
            else:
                # No row capture: fall back to the padded payload, stripping the right padding.
                completion_texts = []
                for row in completion_ids:
                    ids = _row_to_ids(row)
                    if pad_id is not None:
                        while ids and ids[-1] == pad_id:
                            ids.pop()
                    completion_texts.append(processing_class.decode(ids, skip_special_tokens=True))
            rows = self._rows if self._rows is not None else [{} for _ in prompt_texts]
            samples = []
            for prompt_text, completion_text, row in zip(prompt_texts, completion_texts, rows, strict=True):
                sample: dict[str, Any] = {"prompt": prompt_text, "completion": completion_text}
                for key in self._keys:
                    if key in row:
                        sample[key] = row[key]
                samples.append(sample)
            mode = "train" if model.training else "eval"
            step = state.global_step
            if mode == "eval":
                artifact = f"generations/eval_step_{step:06d}_batch_{self._eval_batches:03d}.json"
                self._eval_batches += 1
            else:
                artifact = f"generations/train_step_{step:06d}.json"
            logged = samples if self._max_samples is None else samples[: self._max_samples]
            if self._format == "table":
                # Column-oriented table; rendered as an interactive table in the run UI. Per-step artifact
                # names keep log_table from appending batches into one file.
                mlflow.log_table(pd.DataFrame(logged), artifact)
            elif self._format == "dataset":
                # One dataset version per logged batch, step in the input tags, so the UI's Datasets viewer
                # lets you pick a step.
                from mlflow.data import from_pandas

                dataset = from_pandas(pd.DataFrame(logged), name="sdft_generations", source="sdft-training")
                mlflow.log_input(dataset, context="training", tags={"step": str(step), "mode": mode})
            else:
                # default=str keeps a non-serializable source value from crashing training.
                mlflow.log_text(json.dumps({"step": step, "samples": logged}, indent=2, default=str), artifact)
            logger.info(
                "Logged %d of %d generated completions to MLflow (%s) at step %d",
                len(logged),
                len(samples),
                self._format,
                step,
            )

    return GenerationLoggingCallback()
