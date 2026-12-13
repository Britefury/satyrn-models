# Model training

Use the `satyrn-unsloth` package to fine-tune models with Unsloth.

## Install

Prerequisites:
- make sure you have a Python version matching `>=3.13.9,<3.15`
- make sure you have an Nvidia driver for CUDA 13, CUDA 12.8 is not supported

Install the `satyrn-unsloth` command into your environment from the `trainer/unsloth` package.

```sh
uv pip install -e ./trainer/unsloth
```

### MoE models

With Unsloth 2026.11.5, Mellum2.1 needs `UNSLOTH_BLOCK_MOE=outside`. Without it, training runs out of GPU memory at
the first CPT step on an A100 80 GB and an RTX PRO 6000 96 GB, with this error:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.12 GiB. GPU 0 has a total capacity of ...
```

If you see this error with Mellum or another MoE model, set the flag before training:

```sh
export UNSLOTH_BLOCK_MOE=outside
```

## Run a fine-tuning experiment

Pass the name of an experiment config to `satyrn-unsloth`.

```sh
satyrn-unsloth --config-name experiment/pep750-qwen2.5-0.5b
```

In experiment config `py3.15` you can swap the model with `model=`, naming any config in 
`trainer/unsloth/configs/model`:

```sh
satyrn-unsloth --config-name experiment/py3.15 model=qwen3.6-27b
```

Anything set in the experiment config can be overridden on the same line:

```sh
satyrn-unsloth --config-name experiment/py3.15 model=qwen3-coder-30b-a3b load_in_4bit=true cpt.batch_size=2
```

## Publish a model

Set `push_to_hub=true` to upload the merged 16-bit model and a `q4_k_m` GGUF after training.
By default, the merged model goes to `$HF_USERNAME/<base model name>`; set
`push_to_hub_path=organization/repo` to choose another repository. The GGUF goes to the same
repository name with `-GGUF` appended. Publishing requires `HF_TOKEN` with write access.

## Self-distillation

Self-distillation runs CPT, rewrites the SFT datasets with the resulting model, then resumes with SFT
on the rewritten data. Each step is a separate process, so the GPU is free for the next one.

1. Run CPT only, saving a checkpoint:

   ```sh
   satyrn-unsloth --config-name experiment/py3.15-qwen3.8-27b \
     save_cpt_checkpoint=true datasets.sft=null datasets.rl=null
   ```

   This writes two formats to `outputs/<run_name>/cpt`: `adapter/`, for resuming, and `merged/`, a
   full model for vLLM. The run fails at startup if that directory already exists.
   `merged/` takes about 2 bytes per parameter, roughly 54 GB for Qwen3.8-27B, and can be deleted
   after distillation.

2. Serve `merged/` and distill every SFT file the experiment uses. See
   [Distill SFT datasets](dataset_generator.md#distill-sft-datasets). Stop the server to free the GPU.

3. Resume with SFT on the distilled data:

   ```sh
   satyrn-unsloth --config-name experiment/py3.15-qwen3.8-27b-distilled
   ```

The `-distilled` experiments set `resume_adapter`, which loads the saved adapter's weights into the
fresh LoRA adapter via the same mechanism as `load_checkpoint`, so the experiment config remains the
source of truth for the adapter's shape; this matches an in-process CPT → SFT run. `r` and
`lora_alpha` of the saved adapter must match the config. The stages that follow, including RL where
the base experiment has it, run as usual.

Compare each distilled run with its vanilla run in MLflow, within a model and with the same CPT
settings. `humaneval` is the proxy for general ability, which should improve or hold; `python_eval`
and `eval_qa` cover the target task. Record the share of distilled rows next to each result.
