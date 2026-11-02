# Dataset generation

Use the `corpus_builder` package to generate fine-tuning datasets.

## Install

Install the `satyrn-dataset` command into your environment from the `corpus_builder` package.

Activate a Python virtual environment and install the package. Use an editable install (`-e`) 
if you plan to change the `corpus_builder` code, so edits take effect without reinstalling:

```sh
$ source /path/to/venv/bin/activate
(venv) $ pip install -e ./corpus_builder
```

## Collecting input material

Before generating a dataset, gather the source documents it draws from.

### Gather Python Enhancement Proposals (PEPs)

Download the PEPs for a Python version into `datasets/inputs/docs/python3.15/`

```sh
satyrn-dataset download-inputs 3.15
```

### Gather recent changes in CPython Docs

To collect and download the documentation changes for CPython, perform the following steps.

Clone CPython into any path on your system:

```sh
git clone --depth 1 https://github.com/python/cpython.git /path/to/cpython
```

Collect the documentation sections tied to changes in a Python version. Make sure that you use the `Doc` 
directory of the CPython repo as the input:

```sh
satyrn-dataset collect-doc-changes 3.15 /path/to/cpython/Doc
```

Writes to `datasets/inputs/docs/python3.15/changes/`.

### Clone GitHub repositories

Shallow-clone a code section (`web`, `datasci`, or `misc`) from `sources-code.yaml` into `datasets/inputs/repos/<section>/`:

```sh
satyrn-dataset download-inputs web
satyrn-dataset download-inputs datasci
satyrn-dataset download-inputs misc
```

## Continued Pretraining (CPT) datasets

`cpt` reads from `--input` (`--input-dir` alias): a directory of `.rst` docs or cloned repositories from [Collecting input material](#collecting-input-material).

```sh
satyrn-dataset cpt --input DIR --output FILE.jsonl
```

When `--input` contains cloned git repositories, `cpt` reads their files and writes one row per file to `--output`.
Otherwise, `cpt` converts every `.rst` file under `--input` to Markdown.

Usage example:

```sh
satyrn-dataset cpt --input datasets/inputs/docs/python3.14 --output datasets/python3.14/cpt.jsonl
satyrn-dataset cpt --input datasets/inputs/docs/python3.15 --output datasets/python3.15/cpt.jsonl

satyrn-dataset cpt --input datasets/inputs/repos/web --output datasets/cpt/web.jsonl
satyrn-dataset cpt --input datasets/inputs/repos/datasci --output datasets/cpt/datasci.jsonl
satyrn-dataset cpt --input datasets/inputs/repos/misc --output datasets/cpt/misc.jsonl
```

## Generating datasets

`sft`, `rl` and `agentic-sft` datasets are generated in two stages. `ideas` reads source material from
`--input` (a directory or a single doc file) and writes a JSONL file of ideas. The dataset generating
command then reads those ideas from `--ideas-path`. An ideas file can be reused for several runs of
its command, but ideas of a specific `kind` are best suited for a particular generator command.

```sh
satyrn-dataset ideas --kind sft --input PATH --output SFT-IDEAS.jsonl       # Ideas for SFT
satyrn-dataset sft   --ideas-path SFT-IDEAS.jsonl --output FILE.jsonl       # Supervised Fine-Tuning (SFT)

satyrn-dataset ideas --kind rl --input PATH --output RL-IDEAS.jsonl         # Ideas for RL
satyrn-dataset rl    --ideas-path RL-IDEAS.jsonl --output FILE.jsonl        # Evaluation / Reinforcement Learning (RL)

satyrn-dataset ideas --kind agentic-sft --input PATH --output AGENTIC-IDEAS.jsonl   # Ideas for agentic SFT
satyrn-dataset agentic-sft --ideas-path AGENTIC-IDEAS.jsonl --output FILE.jsonl     # Agentic multi-turn SFT
```

Pass `--limit` to a dataset generating command to process only the first N ideas.

> [!NOTE]
> All generators currently use an LLM via the DeepSeek API. A `DEEPSEEK_API_KEY` is required in your environment (or a `.env` file - see `.env.example`).
>
> Pass `--model` (or set `LLM_MODEL_NAME`) to choose the model (default `deepseek-v4-flash`), and `DEEPSEEK_BASE_URL` to use a different DeepSeek-compatible endpoint (default `https://api.deepseek.com`).

> [!NOTE]
> Each dataset generation run logs the ideas it has processed, including failed ones, in a `.progress` file next to `--output`.
> Pass `--append` to resume automatically (skipping logged ideas), or `--overwrite` to clear both `--output` and `.progress` without prompting.

### Generate ideas

`ideas` asks an LLM to propose up to 50 distinct ideas for each source document, shaped by `--kind`.
Each row of `--output` holds one idea:

- `description`: what the example or task should demonstrate;
- `python_version`: the target Python version;
- `kind`: `sft`, `rl`, `agentic-sft` or `use-case`
- `doc_path`: the absolute path of the source document the idea came from.

> [!IMPORTANT]
> Because `doc_path` is absolute and the dataset generating command re-reads the source document,
> keep the source documents in place, and generate ideas on the same machine (or with the same
> paths) that will run it.

Pass `--preview` to print each document's ideas as they are saved, and `--workers` to process
several source documents in parallel (defaults to 1).

Generate ideas for a single PEP with preview:

```sh
satyrn-dataset ideas -i datasets/inputs/docs/python3.14/PEP750.rst -o datasets/python3.14/ideas-sft.jsonl --python-version 3.14 --kind sft --preview
```

Generate ideas across all downloaded documents, 8 documents at a time:

```sh
satyrn-dataset ideas -i datasets/inputs/docs/python3.15 -o datasets/python3.15/ideas-sft.jsonl --python-version 3.15 --kind sft --workers 8
satyrn-dataset ideas -i datasets/inputs/docs/python3.15 -o datasets/python3.15/ideas-rl.jsonl --python-version 3.15 --kind rl --workers 8
```

### Generate Supervised Fine-Tuning (SFT) datasets

`sft` uses an LLM to turn each idea from an [ideas file](#generate-ideas) into a prompt-response
pair demonstrating a new Python feature, using the idea's source document as context.

Each idea is verified by running in sandboxed Docker containers for the target Python version and
its immediate predecessor. Examples are rejected if both versions produce equivalent output.

Docker is _required_, gVisor (`runsc` runtime) is _recommended_ for sandbox safety. You can verify if both are set 
up in your environment:

```sh
docker run --rm hello-world
docker run --rm --runtime=runsc hello-world
```

Output is written one row per conversation to `--output`, appending as it goes so partial progress
survives an interruption.

#### Usage

Pass `--preview` to print each generated conversation to the terminal as it's saved, useful for
sanity-checking output quality while a run is in progress.

Generating examples from an ideas file with preview:

```sh
satyrn-dataset sft -i datasets/python3.14/ideas-sft.jsonl -o datasets/python3.14/sft.jsonl --python-version 3.14 --preview
```

Pass `--workers` to generate several conversations (one per idea) in parallel. Defaults to 1.

Generating examples 24 at a time:

```sh
satyrn-dataset sft -i datasets/python3.15/ideas-sft.jsonl -o datasets/python3.15/sft.jsonl --python-version 3.15 --workers 24
```

### Generate Agentic SFT datasets

`agentic-sft` records a coding agent working on a task over several tool-calling turns. For each
idea, an LLM writes a task: an initial code file, a user prompt, an expected solution and tests.

An agent then runs inside Pi in a Docker container, completing the task.
The generated solution is verified using the task's tests.

This agentic session, with all issued tool calls, is recorded as a single dataset entry.

Choose the Pi model with `--agent-model`: `deepseek/deepseek-flash` (default) or
`deepseek/deepseek-v4-pro`.

```sh
satyrn-dataset agentic-sft -i datasets/python3.14/ideas-agentic-sft.jsonl -o datasets/python3.14/agentic-sft.jsonl --python-version 3.14 --preview
```

### Distill SFT datasets

`distill` implements Self-Distillation Fine-Tuning ([Yang et al.](https://arxiv.org/abs/2402.13669)).
A seed model rewrites each SFT response, given the instruction and, in the paper's `full` mode, the
original response as a reference. A rewrite that passes the checks below replaces the original;
otherwise the original is kept. Training on the result stays closer to the model's own distribution
than training on the originals.

The seed is the model after CPT, because that is the model SFT starts from. The full workflow is in
[Self-distillation](trainer_unsloth.md#self-distillation).

#### Serve the seed model

vLLM has its own environment in `serving/vllm`, which is Linux-only:

```sh
cd serving/vllm
uv sync
uv run vllm serve <model> --served-model-name seed --port 8000 \
  --max-num-seqs 64 --reasoning-parser qwen3
```

`<model>` is a local checkpoint or a HuggingFace repo ID:

| Model | After CPT | Unmodified |
| --- | --- | --- |
| Qwen3.8-27B | `../../outputs/py3.15-Qwen3.8-27B/cpt/merged` | `unsloth/Qwen3.8-27B` |
| Ornith-1.5-9B | `../../outputs/py3.15-Ornith-1.5-9B/cpt/merged` | `ornith-ai/Ornith-1.5-9B` |

A repo ID downloads to the HuggingFace cache on first use, and reuses anything `hf download` already
fetched. An unmodified model is useful for testing the pipeline, but its rewrites don't match an SFT
run that starts from CPT, so don't write them to the `distilled/` paths the `-distilled` experiments
read.

Both models use the `qwen3_5` architecture. `--reasoning-parser qwen3` puts the reasoning in a
separate field, which `--thinking` needs: without it, every row is rejected as `empty`.

`--max-num-seqs 64` is needed because vLLM's default of 1024 exceeds the Mamba cache blocks that
Qwen3.8-27B leaves on one 96 GB GPU, which stops the server at startup with
`max_num_seqs (1024) exceeds available Mamba cache blocks`. Keep it at or above `distill --workers`,
or requests queue.

`--served-model-name seed` matches the default of `distill --model`.

Point `distill` at the server root, without `/v1`, using `VLLM_BASE_URL`, which `.env.example` sets
to `http://localhost:8000`.

#### Usage

Smoke test on the first 20 rows, then read them in the [viewer](#viewing-datasets):

```sh
satyrn-dataset distill -i datasets/python3.15/sft.jsonl \
  -o datasets/python3.15/distilled/qwen3.8-27b/sft.jsonl \
  --distill-mode rephrase --workers 16 --limit 20
```

`--thinking` asks the model to think, and replaces `trace` with its reasoning. Without it, `trace` is
left as is, except with `--distill-mode rephrase`. Set `--max-seq-len` to the experiment's `sft.seq_len`; it and `--max-tokens` default to 1280.

`--distill-mode` chooses what the model sees:

| Mode | Prompt | Use with |
| --- | --- | --- |
| `full` (default) | The paper's prompt: the instruction and the original response | Rewriting the response alone |
| `rephrase` | The instruction, original trace and original response, asking for both to be rephrased under the same section titles | Datasets trained with `enable_thinking: true` |
| `no_reference` | The instruction alone | Models that already know the new features |

`rephrase` is the mode for models trained with thinking, and departs from the paper by applying the
rewrite to the trace. It can't be combined with `--thinking`: the trace is written as ordinary output,
and the instruction is left as it is.

Avoid thinking with a prompt that holds the original. With `--thinking`, `full` rejects nearly every
rewrite as `leak`, because the model quotes the prompt back in its reasoning, and rewording the prompt
or forbidding the mention doesn't stop it. Without `--thinking`, `full` works but keeps the original
trace, which then describes the old code. `no_reference` has nothing to quote, but the model has to
recall the features unaided: both unmodified and CPT models spent their tokens trying and were rejected
as `truncated`.

Don't change the mode when resuming, or the output file will mix rewrites from both.

Rows are written in input order, so a restart resumes after the last row in the output file, and
the trainer's seeded split picks the same train and eval rows as the undistilled dataset. Delete the
output file to start again.

The code comes from locally tuned models, so the command exits at startup if gVisor isn't registered
with Docker, unless you pass `--allow-unsandboxed`.

#### Checks

The first check that fails keeps the original row, and is recorded in `distill_rejection`:

| Rejection | The rewrite is rejected if |
| --- | --- |
| `truncated` | `finish_reason` is not `stop` |
| `sections` | With `rephrase`: the output isn't the `### Reasoning:` and `### Response:` sections |
| `empty` | Its content is empty, or its reasoning is with `--thinking` or `rephrase` |
| `too_long` | Instruction tokens plus completion tokens exceed `--max-seq-len` |
| `leak` | Its content or reasoning mentions a `reference answer` or `reference response` |
| `code_blocks` | It doesn't have exactly one ` ```python ` block |
| `syntax` | The code has a syntax error on the target Python |
| `runtime` | The code doesn't exit 0 within the timeout on the target Python |
| `no_new_feature` | The code doesn't exit 1 on the immediately preceding Python |
| `output_mismatch` | With `--match-expected-output`: its output differs from the original's |

`no_new_feature` is stricter than `sft`, which only requires the output to differ. Rewrites of rows
that show changed behaviour without failing on the prior version are rejected, as are rewrites of
rows that deliberately end in an error.

`--max-attempts` resamples a rejected row, with no feedback to the model. It defaults to 1, which
matches the paper.

The end-of-run report gives the number of distilled rows, the paper's mix ratio, and a count per
rejection reason. Few distilled rows means the run is mostly vanilla SFT and says little about
distillation.

The same counts appear on one line under the progress bar and update as each row finishes, so a
poor run shows early. They include rows from earlier runs when resuming. The line is trimmed to the
terminal's width, so rare rejection reasons at its end may be hidden on a narrow terminal.

#### Output

Rows have the input's schema plus `distilled` and `distill_rejection`. An accepted row replaces
`completion`, `code` and `expected_output`, and with `--thinking` or `rephrase` also `trace`. `expected_output`
becomes the rewrite's actual output on the target Python.


### Generate evaluation and Reinforcement Learning datasets

`rl` turns each idea from an [ideas file](#generate-ideas) into a small callable programming task,
using the idea's source document as context. Each JSONL row contains:

- `prompt`: a self-contained problem and callable signature;
- `test_cases`: 5-12 independent checks, each with a documented input, expected output, and executable assertion;
- `solution`: a reference implementation used to verify the tests; and
- `metadata`: the source document, normalized PEP identifier when applicable, Python version,
  originating idea, entry point, and test count.

The reference solution must pass every test under the target Python version. The same solution and
suite are then run under the immediately preceding version, and the row is rejected if all tests
still pass there. A candidate model response can be scored by running every test independently and
using `passed_tests / total_tests`, producing a score between 0 and 1.

Docker has the same requirements as for `sft`. Generate from an ideas file with preview:

```sh
satyrn-dataset rl -i datasets/python3.15/ideas-rl.jsonl -o datasets/python3.15/rl.jsonl --python-version 3.15 --preview
```

Generate with parallel workers (one task per idea at a time):

```sh
satyrn-dataset rl -i datasets/python3.15/ideas-rl.jsonl -o datasets/python3.15/rl.jsonl --python-version 3.15 --workers 24
```

## Viewing datasets

`viewer` lets you read a dataset in the browser as chat sessions between a user and an LLM agent,
including tool calls. Use it to review the datasets you generate.

### Build the frontend

The viewer UI is a TypeScript app in `corpus_builder/frontend`. Its built bundle is not checked in,
so build it once (and again after pulling frontend changes). Node.js and npm are required:

```sh
cd corpus_builder/frontend
npm install
npm run build
```

This writes the bundle to `corpus_builder/src/satyrn/dataset/viewer/static/`, where the
`satyrn-dataset` package serves it from. If you skip this step, the viewer responds with a
"Frontend not built" page.

### Run the viewer

```sh
satyrn-dataset viewer datasets/python3.15/rl.jsonl
```

Then open <http://127.0.0.1:5000/>. Options:

- `--port PORT`: port to listen on (default `5000`);
- `--host HOST`: interface to bind to (default `127.0.0.1`; use `0.0.0.0` to reach it from another machine);
- `--debug`: enable the Flask debug reloader.

The dataset is read once at startup, so restart the viewer to see rows added after it started.

For frontend development with hot reloading, see `corpus_builder/frontend/README.md`.
