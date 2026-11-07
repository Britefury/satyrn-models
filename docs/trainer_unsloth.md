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

Unsloth installs `trl==0.24.0` which has a known bug [trl#6105](https://github.com/huggingface/trl/issues/6105),
and caps `trl<=1.15.0`, but `vllm==0.32.0` (used for SDFT generation) needs `trl>=1.17.0`. Run the install
from the repo root so the `trl==1.17.1` override in `uv.toml` applies, or upgrade `trl` afterwards:

```sh
uv pip install "trl==1.17.1"
```

`vllm==0.32.0` requires `torch==2.13.0` and `torchvision==0.28.0`.

If upgrading an environment that had `vllm==0.23.0`, uninstall the leftover `flashinfer-cubin`. vLLM 0.32 doesn't
use it, and its stale version makes flashinfer raise `flashinfer-cubin version (0.6.12) does not match flashinfer
version (0.7.0.post1)`:

```sh
uv pip uninstall flashinfer-cubin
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
