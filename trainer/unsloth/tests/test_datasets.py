"""Reading JSONL training data."""

from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer

from satyrn.trainer.unsloth.dataset_packing import pack_documents
from satyrn.trainer.unsloth.run import (
    load_dataset,
    render_conversations_into_text_field,
    render_sdft_conversations_into_text_field,
)


def test_reads_one_or_many_files(tmp_path: Path) -> None:
    """A lone path and a list of paths both load; the list concatenates in order."""
    first = tmp_path / "first.jsonl"
    first.write_text('{"text": "one"}\n{"text": "two"}\n')
    second = tmp_path / "second.jsonl"
    second.write_text('{"text": "three"}\n')

    assert list(load_dataset(str(first))["text"]) == ["one", "two"]
    assert list(load_dataset([str(first), str(second)])["text"]) == ["one", "two", "three"]


def test_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "padded.jsonl"
    path.write_text('\n{"text": "one"}\n\n{"text": "two"}\n\n')

    assert list(load_dataset(str(path))["text"]) == ["one", "two"]


def test_packed_sequences_fit_seq_len() -> None:
    """Sequences come back one token short of seq_len, leaving room for the trainer's EOS."""
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    text = " ".join(f"token{index}" for index in range(2000))
    dataset = Dataset.from_list([{"text": text}])

    packed = pack_documents(dataset, tokenizer, 64)

    lengths = [len(tokenizer(sequence, add_special_tokens=False).input_ids) for sequence in packed["text"]]
    assert len(packed) > len(dataset)
    assert max(lengths) == 63


class RecordingTokenizer:
    """A tokenizer whose chat template call records its arguments and renders a fixed text."""

    def apply_chat_template(self, messages: list[dict], tools: list[dict] | None, tokenize: bool) -> str:
        self.messages = messages
        self.tools = tools
        return "rendered"


def test_render_passes_the_whole_session_and_the_tools() -> None:
    tool_call = {"id": "call_1", "function": {"name": "bash", "arguments": {"command": "ls"}}}
    prompt = [{"role": "user", "content": "List the files"}]
    completion = [
        {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "a.py"},
        {"role": "assistant", "content": "One file"},
    ]
    tools = [{"type": "function", "function": {"name": "bash"}}]
    tokenizer = RecordingTokenizer()

    dataset = render_conversations_into_text_field(
        [{"prompt": prompt, "completion": completion, "tools": tools}], tokenizer, enable_thinking=False
    )

    assert dataset["text"] == ["rendered"]
    assert tokenizer.messages == prompt + completion
    assert tokenizer.tools == tools


def test_render_attaches_the_trace_when_thinking() -> None:
    row = {"prompt": [], "completion": [{"role": "assistant", "content": "Answer"}], "trace": "Reasoning"}
    tokenizer = RecordingTokenizer()

    render_conversations_into_text_field([row], tokenizer, enable_thinking=True)

    assert tokenizer.messages == [{"role": "assistant", "content": "Answer", "reasoning_content": "Reasoning"}]
    assert tokenizer.tools is None


def test_render_keeps_inline_reasoning_only_when_thinking() -> None:
    completion = [{"role": "assistant", "content": "Answer", "reasoning_content": "Reasoning"}]
    row = {"prompt": [], "completion": completion}
    tokenizer = RecordingTokenizer()

    render_conversations_into_text_field([row], tokenizer, enable_thinking=True)
    assert tokenizer.messages == completion

    render_conversations_into_text_field([row], tokenizer, enable_thinking=False)
    assert tokenizer.messages == [{"role": "assistant", "content": "Answer"}]


class ThinkingRecognizerTokenizer:
    """Renders an assistant turn's reasoning in fake native thinking tokens, recording its calls."""

    def __init__(self) -> None:
        self.thinking_calls: list[list[dict]] = []

    def apply_chat_template(self, messages: list[dict], tools: list[dict] | None, tokenize: bool) -> str:
        assert tools is None and tokenize is False and messages[0]["role"] == "assistant"
        self.thinking_calls.append(messages)
        return f"assistant\\nthink\\n{messages[0]['reasoning_content']}\\nthink\\n"


def sdft_row() -> dict:
    return {
        "prompt": [{"role": "user", "content": "Prompt"}],
        "completion": [{"role": "assistant", "content": "Answer"}],
        "trace": "Trace",
    }


def sdft_template() -> str:
    return "{% if trace %}trace={{ trace }}\\n{% endif %}answer={{ answer }}"


def test_sdft_render_passes_the_trace_as_native_thinking() -> None:
    tokenizer = ThinkingRecognizerTokenizer()

    dataset = render_sdft_conversations_into_text_field(
        Dataset.from_list([sdft_row()]),
        tokenizer,
        enable_thinking=True,
        privileged_context_template=sdft_template(),
        trace_as_model_thinking=True,
    )

    assert tokenizer.thinking_calls == [[{"role": "assistant", "reasoning_content": "Trace"}]]
    assert dataset["prompt"][0] == sdft_row()["prompt"]
    assert dataset["privileged_context"][0] == ("trace=assistant\\nthink\\nTrace\\nthink\\n\\nanswer=Answer")
    assert dataset.column_names == ["prompt", "privileged_context"]


def test_sdft_render_passes_raw_trace_by_default() -> None:
    """Without `trace_as_model_thinking`, the trace reaches the template as raw prose."""
    tokenizer = ThinkingRecognizerTokenizer()

    dataset = render_sdft_conversations_into_text_field(
        Dataset.from_list([sdft_row()]),
        tokenizer,
        enable_thinking=True,
        privileged_context_template=sdft_template(),
    )

    assert tokenizer.thinking_calls == []
    assert dataset["privileged_context"][0] == "trace=Trace\\nanswer=Answer"


def test_sdft_render_without_trace_leaves_placeholders_empty() -> None:
    row = sdft_row()
    del row["trace"]
    tokenizer = ThinkingRecognizerTokenizer()

    dataset = render_sdft_conversations_into_text_field(
        Dataset.from_list([row]), tokenizer, enable_thinking=True, privileged_context_template=sdft_template()
    )

    assert tokenizer.thinking_calls == []
    assert dataset["privileged_context"][0] == "answer=Answer"


def test_sdft_render_ignores_the_trace_when_thinking_is_off() -> None:
    tokenizer = ThinkingRecognizerTokenizer()

    dataset = render_sdft_conversations_into_text_field(
        Dataset.from_list([sdft_row()]), tokenizer, enable_thinking=False, privileged_context_template=sdft_template()
    )

    assert tokenizer.thinking_calls == []
    assert dataset["privileged_context"][0] == "answer=Answer"


def test_sdft_render_keep_columns_passes_source_keys_through() -> None:
    """keep_columns survives the render for the generation logger; every other source column is dropped."""
    row = {**sdft_row(), "idea": "idea-a", "pep": "PEP 750", "filename": "dropped.json"}

    dataset = render_sdft_conversations_into_text_field(
        Dataset.from_list([row]),
        ThinkingRecognizerTokenizer(),
        enable_thinking=False,
        privileged_context_template=sdft_template(),
        keep_columns=["idea", "pep", "missing"],
    )

    assert set(dataset.column_names) == {"prompt", "privileged_context", "idea", "pep"}
    assert dataset["idea"][0] == "idea-a"
    assert dataset["pep"][0] == "PEP 750"
