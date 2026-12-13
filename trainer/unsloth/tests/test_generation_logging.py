"""The generation-logging callback writes the student's SDFT rollouts to MLflow as JSON artifacts."""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from satyrn.trainer.unsloth import generation_logging
from satyrn.trainer.unsloth.generation_logging import make_generation_logging_callback


class FakeTokenizer:
    pad_token_id = 0

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        ids = list(ids)
        if skip_special_tokens:
            ids = [token for token in ids if token != self.pad_token_id]
        return ",".join(map(str, ids))


def fire(callback: Any, prompt_ids: list, completion_ids: list, step: int = 0, training: bool = True) -> None:
    state = SimpleNamespace(is_world_process_zero=True, global_step=step)
    model = SimpleNamespace(training=training)
    callback.on_self_distillation_batch_prepared(
        args=SimpleNamespace(),
        state=state,
        control=SimpleNamespace(),
        model=model,
        processing_class=FakeTokenizer(),
        prompt_ids=prompt_ids,
        completion_ids=completion_ids,
    )


@pytest.fixture
def logged(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Capture mlflow.log_text calls as (artifact, text) pairs."""
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(generation_logging.mlflow, "log_text", lambda text, artifact: calls.append((artifact, text)))
    return calls


def test_logs_decoded_prompt_and_completion_stripping_padding(logged: list[tuple[str, str]]) -> None:
    callback = make_generation_logging_callback()

    # Left-padded prompt, right-padded completion.
    fire(callback, prompt_ids=[[0, 0, 1, 2]], completion_ids=[[3, 4, 0, 0]], step=0)

    assert len(logged) == 1
    artifact, text = logged[0]
    assert artifact == "generations/train_step_000000.json"
    payload = json.loads(text)
    assert payload["step"] == 0
    assert payload["samples"] == [{"prompt": "1,2", "completion": "3,4"}]


def test_logs_every_nth_generation_batch(logged: list[tuple[str, str]]) -> None:
    callback = make_generation_logging_callback(every=4)

    fire(callback, prompt_ids=[[1]], completion_ids=[[2]], step=2)
    assert logged == []
    fire(callback, prompt_ids=[[1]], completion_ids=[[2]], step=4)

    assert [artifact for artifact, _ in logged] == ["generations/train_step_000004.json"]


def test_caps_samples_per_artifact(logged: list[tuple[str, str]]) -> None:
    callback = make_generation_logging_callback(max_samples=1)

    fire(callback, prompt_ids=[[1], [5]], completion_ids=[[2], [6]], step=8)

    payload = json.loads(logged[0][1])
    assert payload["samples"] == [{"prompt": "1", "completion": "2"}]


def test_max_samples_none_logs_the_whole_batch(logged: list[tuple[str, str]]) -> None:
    callback = make_generation_logging_callback(max_samples=None)

    fire(callback, prompt_ids=[[1], [5], [7]], completion_ids=[[2], [6], [8]], step=8)

    payload = json.loads(logged[0][1])
    assert len(payload["samples"]) == 3


def test_eval_batches_get_a_batch_counter(logged: list[tuple[str, str]]) -> None:
    """The global step does not advance during an eval, so eval artifacts need a per-batch suffix."""
    callback = make_generation_logging_callback()

    fire(callback, prompt_ids=[[1]], completion_ids=[[2]], step=10, training=False)
    fire(callback, prompt_ids=[[3]], completion_ids=[[4]], step=10, training=False)

    assert [artifact for artifact, _ in logged] == [
        "generations/eval_step_000010_batch_000.json",
        "generations/eval_step_000010_batch_001.json",
    ]


class FakeSdftTrainer:
    """Stands in for SDFTTrainer.sample_rollouts: returns a batch and serves the exact completion ids."""

    def __init__(self, completion_ids_list: list[list[int]]) -> None:
        self.completion_ids_list = completion_ids_list
        self.seen_inputs: list[dict] | None = None

    def sample_rollouts(self, inputs: list[dict]) -> dict:
        self.seen_inputs = inputs
        return {"batch": True}

    def _get_completion_ids_list(self, batch: dict) -> list[list[int]]:
        assert batch == {"batch": True}
        return self.completion_ids_list


def test_copies_selected_source_keys_into_each_sample(logged: list[tuple[str, str]]) -> None:
    callback = make_generation_logging_callback(keys=["idea", "pep"])
    trainer = FakeSdftTrainer(completion_ids_list=[[3, 4], [5]])
    callback.attach_to_trainer(trainer)
    rows = [
        {"prompt": [{"role": "user", "content": "A"}], "idea": "idea-a", "pep": "PEP 750", "code": "dropped"},
        {"prompt": [{"role": "user", "content": "B"}], "idea": "idea-b"},  # no pep key
    ]
    trainer.sample_rollouts(rows)

    # The event payload still carries padded tensors; the captured rows and exact ids take over.
    fire(callback, prompt_ids=[[0, 1], [0, 2]], completion_ids=[[9, 9, 0], [9, 0]], step=0)

    payload = json.loads(logged[0][1])
    assert payload["samples"] == [
        {"prompt": "1", "completion": "3,4", "idea": "idea-a", "pep": "PEP 750"},
        {"prompt": "2", "completion": "5", "idea": "idea-b"},
    ]


def test_empty_keys_log_only_prompt_and_completion(logged: list[tuple[str, str]]) -> None:
    callback = make_generation_logging_callback(keys=[])
    trainer = FakeSdftTrainer(completion_ids_list=[[3]])
    callback.attach_to_trainer(trainer)
    trainer.sample_rollouts([{"prompt": [], "idea": "idea-a"}])

    fire(callback, prompt_ids=[[1]], completion_ids=[[9, 0]], step=0)

    payload = json.loads(logged[0][1])
    assert payload["samples"] == [{"prompt": "1", "completion": "3"}]


def test_table_format_logs_an_mlflow_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """log_generations_format=table renders the batch as an interactive table at the same per-step artifact."""
    tables: list[tuple[str, object]] = []
    monkeypatch.setattr(generation_logging.mlflow, "log_table", lambda data, artifact: tables.append((artifact, data)))
    monkeypatch.setattr(
        generation_logging.mlflow,
        "log_text",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("json path must not run")),
    )
    callback = make_generation_logging_callback(format="table", keys=["idea"])
    trainer = FakeSdftTrainer(completion_ids_list=[[3, 4]])
    callback.attach_to_trainer(trainer)
    trainer.sample_rollouts([{"prompt": [], "idea": "idea-a"}])

    fire(callback, prompt_ids=[[1]], completion_ids=[[9, 0]], step=8)

    assert len(tables) == 1
    artifact, data = tables[0]
    assert artifact == "generations/train_step_000008.json"
    assert data.to_dict(orient="list") == {
        "prompt": ["1"],
        "completion": ["3,4"],
        "idea": ["idea-a"],
    }


def test_dataset_format_logs_a_dataset_input_with_the_step_tagged(monkeypatch: pytest.MonkeyPatch) -> None:
    """log_generations_format=dataset lands in the UI's Datasets viewer, one version per batch."""
    inputs: list[tuple[object, str | None, dict | None]] = []
    monkeypatch.setattr(
        generation_logging.mlflow, "log_input", lambda dataset, context, tags: inputs.append((dataset, context, tags))
    )
    callback = make_generation_logging_callback(format="dataset")

    fire(callback, prompt_ids=[[1], [2]], completion_ids=[[3], [4]], step=16)

    assert len(inputs) == 1
    dataset, context, tags = inputs[0]
    assert context == "training"
    assert tags == {"step": "16", "mode": "train"}
    assert dataset.name == "sdft_generations"
    assert dataset.df.to_dict(orient="list") == {"prompt": ["1", "2"], "completion": ["3", "4"]}


def test_skips_non_main_processes(logged: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch) -> None:
    callback = make_generation_logging_callback()
    state = SimpleNamespace(is_world_process_zero=False, global_step=0)

    callback.on_self_distillation_batch_prepared(
        args=SimpleNamespace(),
        state=state,
        control=SimpleNamespace(),
        model=SimpleNamespace(training=True),
        processing_class=FakeTokenizer(),
        prompt_ids=[[1]],
        completion_ids=[[2]],
    )

    assert logged == []
