"""Entry point for the satyrn-unsloth trainer CLI."""

from __future__ import annotations

import functools
import json
import logging
import shutil
from importlib.metadata import distributions
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

import hydra
import mlflow
from datasets import Dataset
from git import Repo
from hydra.core.hydra_config import HydraConfig
from jinja2 import Environment
from mlflow.utils.git_utils import get_git_branch, get_git_commit
from mlflow.utils.mlflow_tags import MLFLOW_GIT_BRANCH, MLFLOW_GIT_COMMIT, MLFLOW_GIT_DIRTY
from omegaconf import DictConfig

from satyrn.trainer.unsloth.config import (
    ExperimentConfig,
    StageName,
    calculate_eval_steps,
    log_config,
    should_evaluate,
    validate_config,
)
from satyrn.trainer.unsloth.dataset_packing import pack_documents
from satyrn.trainer.unsloth.epoch_callback import make_epoch_end_callback
from satyrn.trainer.unsloth.eval.inspect_runner import log_eval_metrics, run_eval_suite
from satyrn.trainer.unsloth.eval.qa import run_eval_qa
from satyrn.trainer.unsloth.generation_logging import make_generation_logging_callback
from satyrn.trainer.unsloth.hub import upload_to_hub
from satyrn.trainer.unsloth.log_capture import tee_output
from satyrn.trainer.unsloth.rl.prompt import to_chat_prompt
from satyrn.trainer.unsloth.rl.reward import reward_correct_code
from satyrn.trainer.unsloth.secrets import load_secrets

if TYPE_CHECKING:
    from torch.nn import Module
    from transformers import PreTrainedTokenizerBase, Trainer

logger = logging.getLogger(__name__)
logging.getLogger("satyrn").setLevel(logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)

CONFIG_DIR = str(Path(__file__).resolve().parents[4] / "configs")


def unsloth_init() -> None:
    """Initialize unsloth and patch the training libraries."""
    global \
        FastModel, \
        FastVisionModel, \
        GRPOConfig, \
        GRPOTrainer, \
        SFTConfig, \
        SFTTrainer, \
        SDFTConfig, \
        SDFTTrainer, \
        torch, \
        train_on_responses_only
    global rescale_adapter_scale

    # Unsloth must be imported first to patch transformers, accelerate, etc.
    from unsloth import FastModel, FastVisionModel  # noqa: I001
    from unsloth.chat_templates import train_on_responses_only
    from peft.helpers import rescale_adapter_scale
    import torch
    from trl.trainer.grpo_config import GRPOConfig
    from trl.trainer.grpo_trainer import GRPOTrainer
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import SFTTrainer
    from trl.experimental.sdft import SDFTConfig, SDFTTrainer

    # Unsloth's generate switches the model to inference mode, which turns gradient checkpointing off, and relies on
    # its patched unwrap_model_for_generation to switch back afterwards. That patch only reaches trl.trainer, not the
    # experimental SDFT trainer, so without this the student forward runs without checkpointing and exhausts memory.
    generate_transformers = SDFTTrainer._generate_transformers

    def generate_transformers_then_restore_training(self, prompt_ids):
        was_training = self.model.training
        use_gradient_checkpointing = next(
            (v for v in (getattr(m, "gradient_checkpointing", False) for m in self.model.modules()) if v),
            False,
        )
        try:
            return generate_transformers(self, prompt_ids)
        finally:
            self.model.for_training(use_gradient_checkpointing=use_gradient_checkpointing)
            if not was_training:
                self.model.eval()

    SDFTTrainer._generate_transformers = generate_transformers_then_restore_training

    # In notebooks, NotebookProgressCallback logs loss to an IPython handle we cannot capture in the logs
    import transformers.trainer
    from transformers.trainer_callback import ProgressCallback

    transformers.trainer.DEFAULT_PROGRESS_CALLBACK = ProgressCallback


def enforce_vllm_eager() -> None:
    """Run TRL's colocated vLLM engine without torch.compile and CUDA graphs."""
    # TRL has no option to pass enforce_eager through to the colocated engine.
    import trl.generation.vllm_generation as vllm_generation

    # Without vLLM, TRL never binds LLM and raises its own install hint when the engine is created.
    if hasattr(vllm_generation, "LLM"):
        vllm_generation.LLM = functools.partial(vllm_generation.LLM, enforce_eager=True)


def read_rows(paths: str | list[str]) -> list[dict]:
    """Read the rows of one or more JSONL files."""
    if isinstance(paths, str):
        paths = [paths]

    rows = []
    for path in paths:
        with Path(path).open() as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def get_output_dir() -> Path:
    """Return the Hydra run directory."""
    return Path(HydraConfig.get().runtime.output_dir)


def load_dataset(paths: str | list[str]) -> Dataset:
    """Read one or more JSONL files into a single dataset."""
    return Dataset.from_list(read_rows(paths))


def render_conversations_into_text_field(
    rows: list[dict], tokenizer: PreTrainedTokenizerBase, enable_thinking: bool
) -> Dataset:
    """Render each prompt+completion row into the text column the trainer tokenizes."""

    def render(row: dict) -> str:
        completion = [dict(message) for message in row["completion"]]
        if not enable_thinking:
            for message in completion:
                message.pop("reasoning_content", None)
        elif "trace" in row:
            completion[0]["reasoning_content"] = row["trace"]
        return tokenizer.apply_chat_template(row["prompt"] + completion, tools=row.get("tools"), tokenize=False)

    return Dataset.from_list([{"text": render(row)} for row in rows])


def render_model_thinking_block(tokenizer: PreTrainedTokenizerBase, trace: str) -> str:
    """
    Render a trace in the model's own thinking syntax.

    Hands the trace to the chat template as an assistant turn's `reasoning_content`, so the result
    carries the model's native thinking delimiters (e.g. Qwen3's `think...think` block) exactly as
    the model emits its own thinking stream, instead of passing raw trace prose into the prompt.
    """
    return tokenizer.apply_chat_template(
        [{"role": "assistant", "reasoning_content": trace}], tools=None, tokenize=False
    )


def render_sdft_conversations_into_text_field(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    enable_thinking: bool,
    privileged_context_template: str,
    trace_as_model_thinking: bool = False,
    keep_columns: list[str] | None = None,
) -> Dataset:
    """
    Reshape each row into `{"prompt": <messages>, "privileged_context": <text>}` for SDFTTrainer.

    The prompt stays conversational: SDFTTrainer applies the chat template itself, with
    `add_generation_prompt=True` and its configured `chat_template_kwargs`, and the teacher
    context builder needs the message list to extract the last user turn. The privileged context is
    a plain string because the trainer's stringifier only reads message `content`, dropping any
    separate reasoning field; it is rendered from a Jinja2 template compiled once here. A trace
    reaches the template as raw prose unless `trace_as_model_thinking` is set, in which case
    `render_model_thinking_block` pre-renders it in the model's native thinking syntax.

    `keep_columns` passes source-dataset columns (e.g. "idea", "pep") through unchanged, so the
    generation logger can attach them to the logged samples; with remove_unused_columns=false the
    trainer's identity collator lets them reach sample_rollouts.
    """
    keep_columns = [key for key in (keep_columns or []) if key in dataset.column_names]
    template = Environment(keep_trailing_newline=True).from_string(privileged_context_template)

    def render(row: dict[str, Any]) -> dict[str, Any]:
        """
        `row` is a dict that takes the form `{
            "prompt": [{"role": "user", "content": <prompt>}],
            "completion": [{"role": "assistant", "content": <response>}],
            "filename": idea.doc_path.name,
            "pep": pep_identifier(idea.doc_path),
            "python_version": idea.python_version,
            "idea": idea.description,
            "code": code_block["code"],
            "trace": code_block["trace"],
            "expected_output": code_block["expected_output"],
        }`
        """
        trace = None
        if enable_thinking and "trace" in row:
            trace = row["trace"]
            if trace_as_model_thinking:
                trace = render_model_thinking_block(tokenizer, trace)

        rendered = {
            "prompt": row["prompt"],
            "privileged_context": template.render(
                trace=trace,
                answer=row["completion"][0].get("content", ""),
            ),
        }
        for key in keep_columns:
            rendered[key] = row[key]
        return rendered

    # Keep only the columns SDFTTrainer declares in _signature_columns (plus keep_columns); a lingering
    # completion column would take the trainer's prompt-completion path instead of the rollout path.
    return dataset.map(render, remove_columns=[c for c in dataset.column_names if c not in keep_columns])


def build_trainer(
    name: StageName,
    model: Module,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    cfg: ExperimentConfig,
    packing: bool = False,
    packing_strategy: str = "bfd",  # best-fit, decreasing document size order; truncates over max_length
) -> SFTTrainer:
    """Split the dataset and build the trainer for one stage."""
    stage = getattr(cfg, name)
    split = dataset.train_test_split(test_size=cfg.eval_ratio, seed=42)
    train_dataset, eval_dataset = split["train"], split["test"]

    eval_steps = stage.eval_steps
    if eval_steps is None:
        eval_steps = calculate_eval_steps(len(train_dataset), stage, cfg.max_steps)
        logger.info("Resolved %s eval_steps=%d", name, eval_steps)

    checkpoint_steps = stage.checkpoint_steps or eval_steps
    checkpoint_dir = get_output_dir() / "checkpoints" / name

    training_args = SFTConfig(
        output_dir=str(checkpoint_dir),
        save_steps=checkpoint_steps,
        per_device_train_batch_size=stage.batch_size,
        per_device_eval_batch_size=stage.eval_batch_size,
        gradient_accumulation_steps=stage.gradient_accumulation_steps,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        report_to="mlflow",
        max_length=stage.seq_len,
        num_train_epochs=stage.num_train_epochs,
        max_steps=cfg.max_steps,
        learning_rate=stage.learning_rate,
        shuffle_dataset=True,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim=cfg.optim,
        packing=packing,
        packing_strategy=packing_strategy,
        dataset_text_field="text",
        seed=cfg.rng_seed,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
    )

    return trainer


def log_dataset_params(dataset_path: str | list[str], trainer: Trainer) -> None:
    """Record the stage's dataset path and training row count on the active MLflow run."""
    mlflow.log_params({"dataset_path": dataset_path, "dataset_train_rows": len(trainer.train_dataset)})


def log_code_version() -> None:
    """Log the git state of the code and attach the installed packages to the run."""
    code_dir = str(Path(__file__).parent)
    branch, commit = get_git_branch(code_dir), get_git_commit(code_dir)
    dirty = Repo(code_dir, search_parent_directories=True).is_dirty()

    logger.info("Git branch %s, commit %s, uncommitted changes: %s", branch, commit, dirty)
    mlflow.set_tags({MLFLOW_GIT_BRANCH: branch, MLFLOW_GIT_COMMIT: commit, MLFLOW_GIT_DIRTY: str(dirty)})

    packages = sorted(f"{package.metadata['Name']}=={package.version}" for package in distributions())
    mlflow.log_text("\n".join(packages), "pip-freeze.txt")


def evaluate_model(
    stage_name: StageName,
    model: Module,
    tokenizer: PreTrainedTokenizerBase,
    config: ExperimentConfig,
    step: int | None = None,
    tag: str | None = None,
) -> None:
    """Run every eval against the model as it stands after stage_name.

    Mid-stage evals pass `step` (the MLflow step for the metrics) and `tag` (e.g. "epoch1", to keep QA trace
    sessions apart); post-stage evals leave both unset.
    """
    with rescale_adapter_scale(model, config.model.peft.adapter_scale):
        run_eval_qa(stage_name, model, tokenizer, tag=tag)
        metadata: dict[str, Any] = {"stage": stage_name}
        if tag is not None:
            metadata["tag"] = tag
        logs = run_eval_suite(model, tokenizer, metadata, get_output_dir() / "evals")
    log_eval_metrics(logs, step=step if step is not None else get_args(StageName).index(stage_name))


def load_adapter_weights(model: Module, checkpoint_dir: str) -> None:
    """Load the LoRA adapter weights saved in checkpoint_dir into model."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    adapter_weights_path = Path(checkpoint_dir) / "adapter_model.safetensors"
    logger.info("Loading adapter weights from %s", adapter_weights_path)
    set_peft_model_state_dict(model, load_file(adapter_weights_path))


@hydra.main(config_path=CONFIG_DIR)
def main(cfg: DictConfig) -> None:
    if not cfg:
        print("Usage: satyrn-unsloth --config-name experiment/<name>")
        return

    output_dir = get_output_dir()
    log_path = output_dir / "run.log"
    evals_dir = output_dir / "evals"
    with tee_output(log_path) as log_file:
        log_config(cfg)
        # Validate before the expensive unsloth/transformers import so a bad config fails in seconds.
        config = validate_config(cfg)

        unsloth_init()
        load_secrets()

        logger.info("Downloading model %s", config.model.name)
        model, processor = FastVisionModel.from_pretrained(
            model_name=config.model.name,
            max_seq_length=config.max_seq_length,
            dtype=None,
            load_in_4bit=config.load_in_4bit,
        )
        # Some model configs ship use_cache=false, which makes generate() recompute every token.
        model.generation_config.use_cache = True
        # Multimodal models return a Processor; text-only training uses its tokenizer.
        tokenizer = getattr(processor, "tokenizer", processor)

        model = FastModel.get_peft_model(
            model,
            r=config.model.peft.r,
            lora_alpha=config.model.peft.lora_alpha,
            lora_dropout=config.model.peft.lora_dropout,
            target_modules=config.model.peft.target_modules,
            finetune_attention_modules=config.model.peft.finetune_attention_modules,
            finetune_mlp_modules=config.model.peft.finetune_mlp_modules,
            finetune_language_layers=config.model.peft.finetune_language_layers,
            finetune_vision_layers=config.model.peft.finetune_vision_layers,
            finetune_audio_layers=config.model.peft.finetune_audio_layers,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=config.rng_seed,
        )
        if config.load_checkpoint:
            load_adapter_weights(model, config.load_checkpoint)
        # logger.info("PEFT model %s", model)
        trainable_params, all_params = model.get_nb_trainable_parameters()
        trainable_percentage = 100 * trainable_params / all_params
        logger.info("Trainable params: %s", f"{trainable_params:,}")
        logger.info("All params: %s", f"{all_params:,}")
        logger.info("Trainable: %.4f%%", trainable_percentage)

        mlflow.enable_system_metrics_logging()
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)

        with mlflow.start_run(run_name=config.run_name):
            try:
                mlflow.log_params(
                    {
                        "torch_version": torch.__version__,
                        "cuda_version": torch.version.cuda,
                        "base_model": config.model.name,
                        "lora_rank": config.model.peft.r,
                        "lora_alpha": config.model.peft.lora_alpha,
                        "lora_dropout": config.model.peft.lora_dropout,
                        "lora_targets": ",".join(config.model.peft.target_modules or []),
                        "finetune_attention_modules": config.model.peft.finetune_attention_modules,
                        "finetune_mlp_modules": config.model.peft.finetune_mlp_modules,
                        "finetune_language_layers": config.model.peft.finetune_language_layers,
                        "finetune_vision_layers": config.model.peft.finetune_vision_layers,
                        "finetune_audio_layers": config.model.peft.finetune_audio_layers,
                        "params_train": trainable_params,
                        "params_total": all_params,
                        "params_train_pct": trainable_percentage,
                    }
                )
                log_code_version()

                if should_evaluate(config, "pre"):
                    logger.info("Model evaluation before training")
                    evaluate_model("pre", model, tokenizer, config)

                if config.datasets.cpt is not None:
                    logger.info("Starting Continuous Pre-Training (CPT) stage")
                    dataset = load_dataset(config.datasets.cpt)
                    packing = config.cpt.packing

                    if packing and config.cpt.prepack_dataset:
                        packed = pack_documents(dataset, tokenizer, config.cpt.seq_len)
                        logger.info("Packed cpt: %d documents into %d sequences", len(dataset), len(packed))
                        dataset = packed
                        logger.warning("Prepacking done, setting packing=false to avoid double packing")
                        packing = False

                    trainer = build_trainer(
                        "cpt",
                        model,
                        tokenizer,
                        dataset,
                        config,
                        packing=packing,
                        packing_strategy="bfd_split",  # best-fit, decreasing doc size order; splits over max_length
                    )

                    with mlflow.start_run(run_name=f"cpt-{config.run_name}", nested=True):
                        mlflow.set_tag("stage", "cpt")
                        log_dataset_params(config.datasets.cpt, trainer)
                        trainer.train()

                    if should_evaluate(config, "cpt"):
                        logger.info("Model evaluation after Continuous Pre-Training (CPT)")
                        evaluate_model("cpt", model, tokenizer, config)

                if config.datasets.sft is not None:
                    logger.info("Starting Supervised Fine-Tuning (SFT) stage")
                    rows = read_rows(config.datasets.sft)
                    dataset = render_conversations_into_text_field(rows, tokenizer, config.model.enable_thinking)

                    trainer = build_trainer("sft", model, tokenizer, dataset, config)
                    trainer = train_on_responses_only(
                        trainer,
                        instruction_part=config.model.template.instruction_part,
                        response_part=config.model.template.response_part,
                    )

                    with mlflow.start_run(run_name=f"sft-{config.run_name}", nested=True):
                        mlflow.set_tag("stage", "sft")
                        log_dataset_params(config.datasets.sft, trainer)
                        trainer.train()

                    if should_evaluate(config, "sft"):
                        logger.info("Model evaluation after Supervised Fine-Tuning (SFT)")
                        evaluate_model("sft", model, tokenizer, config)

                if config.datasets.sdft is not None:
                    logger.info("Starting Self-distillation Fine-Tuning (SDFT) stage")
                    dataset = load_dataset(config.datasets.sdft)
                    dataset = render_sdft_conversations_into_text_field(
                        dataset,
                        tokenizer,
                        config.model.enable_thinking,
                        config.sdft.privileged_context_template,
                        config.sdft.trace_as_model_thinking,
                        keep_columns=config.sdft.log_generation_keys if config.sdft.log_generations else None,
                    )
                    if config.sdft.eval_steps is None:
                        # Periodic eval is off, so nothing is held out.
                        train_dataset, eval_dataset = dataset, None
                    else:
                        # An int test_size holds out exactly that many rows.
                        test_size = config.sdft.max_eval_samples or config.eval_ratio
                        split = dataset.train_test_split(test_size=test_size, seed=42)
                        train_dataset, eval_dataset = split["train"], split["test"]

                    sdft_args = SDFTConfig(
                        output_dir="outputs/sdft",
                        per_device_train_batch_size=config.sdft.batch_size,
                        per_device_eval_batch_size=config.sdft.eval_batch_size,
                        gradient_accumulation_steps=config.sdft.gradient_accumulation_steps,
                        logging_steps=cfg.logging_steps,
                        eval_strategy="no" if config.sdft.eval_steps is None else "steps",
                        eval_steps=config.sdft.eval_steps,
                        report_to="mlflow",
                        num_train_epochs=config.sdft.num_train_epochs,
                        max_steps=config.max_steps,
                        learning_rate=config.sdft.learning_rate,
                        bf16=torch.cuda.is_bf16_supported(),
                        fp16=not torch.cuda.is_bf16_supported(),
                        optim=config.optim,
                        # SDFT loss parameters
                        distillation_alpha=config.sdft.distillation_alpha,
                        distillation_mode=config.sdft.distillation_mode,
                        distillation_topk=config.sdft.distillation_topk,
                        distillation_is_clip=config.sdft.distillation_is_clip,
                        distillation_add_tail=config.sdft.distillation_add_tail,
                        num_loss_tokens_to_skip=config.sdft.num_loss_tokens_to_skip,
                        # Teacher parameters
                        teacher_model_kind=config.sdft.teacher_model_kind,
                        teacher_update_rate=config.sdft.teacher_update_rate,
                        teacher_sync_steps=config.sdft.teacher_sync_steps,
                        # Teacher-conditioned generation
                        generate_from_teacher=config.sdft.generate_from_teacher,
                        teacher_prompt_template=config.sdft.teacher_prompt_template,
                        # Model parameters
                        model_init_kwargs=config.sdft.model_init_kwargs,
                        trust_remote_code=config.sdft.trust_remote_code,
                        disable_dropout=config.sdft.disable_dropout,
                        # Data preprocessing
                        remove_unused_columns=config.sdft.remove_unused_columns,
                        max_prompt_length=config.sdft.max_prompt_length,
                        shuffle_dataset=config.sdft.shuffle_dataset,
                        # Generation parameters
                        num_generations=config.sdft.num_generations,
                        num_generations_eval=config.sdft.num_generations_eval,
                        max_completion_length=config.sdft.max_completion_length,
                        temperature=config.sdft.temperature,
                        top_p=config.sdft.top_p,
                        top_k=config.sdft.top_k,
                        min_p=config.sdft.min_p,
                        repetition_penalty=config.sdft.repetition_penalty,
                        cache_implementation=config.sdft.cache_implementation,
                        generation_kwargs=config.sdft.generation_kwargs,
                        # enable_thinking drives the template the trainer applies; an explicit
                        # chat_template_kwargs entry may override it.
                        chat_template_kwargs={
                            "enable_thinking": config.model.enable_thinking,
                            **(config.sdft.chat_template_kwargs or {}),
                        },
                        ds3_gather_for_generation=config.sdft.ds3_gather_for_generation,
                        # vLLM generation acceleration
                        use_vllm=config.sdft.use_vllm,
                        use_teacher_server=config.sdft.use_teacher_server,
                        vllm_mode=config.sdft.vllm_mode,
                        vllm_model_impl=config.sdft.vllm_model_impl,
                        vllm_enable_sleep_mode=config.sdft.vllm_enable_sleep_mode,
                        vllm_server_base_url=config.sdft.vllm_server_base_url,
                        vllm_server_host=config.sdft.vllm_server_host,
                        vllm_server_port=config.sdft.vllm_server_port,
                        vllm_group_port=config.sdft.vllm_group_port,
                        vllm_server_timeout=config.sdft.vllm_server_timeout,
                        vllm_tensor_parallel_size=config.sdft.vllm_tensor_parallel_size,
                        vllm_gpu_memory_utilization=config.sdft.vllm_gpu_memory_utilization,
                        vllm_max_model_length=config.sdft.vllm_max_model_length,
                        # Training parameters
                        num_iterations=config.sdft.num_iterations,
                        generation_batch_size=config.sdft.generation_batch_size,
                        steps_per_generation=config.sdft.steps_per_generation,
                    )

                    if config.sdft.use_vllm and config.sdft.vllm_enforce_eager:
                        enforce_vllm_eager()
                    sdft_train = SDFTTrainer(
                        model=model,
                        processing_class=tokenizer,
                        train_dataset=train_dataset,
                        eval_dataset=eval_dataset,
                        args=sdft_args,
                    )
                    if config.sdft.eval_each_epoch or config.sdft.save_each_epoch:
                        sdft_train.add_callback(
                            make_epoch_end_callback(
                                "sdft",
                                model,
                                tokenizer,
                                evaluate=(
                                    functools.partial(evaluate_model, "sdft", model, tokenizer, config)
                                    if config.sdft.eval_each_epoch
                                    else None
                                ),
                                save_dir=output_dir / "checkpoints" if config.sdft.save_each_epoch else None,
                            )
                        )
                    if config.sdft.log_generations:
                        # Fires inside the nested sdft run below, so the artifacts land on that run.
                        generation_logger = make_generation_logging_callback(
                            every=config.sdft.log_generations_every,
                            max_samples=config.sdft.max_generations_logged,
                            keys=config.sdft.log_generation_keys,
                            format=config.sdft.log_generations_format,
                        )
                        if config.sdft.log_generation_keys:
                            # Capture the source rows of each generation batch so the logger can copy the keys.
                            generation_logger.attach_to_trainer(sdft_train)
                        sdft_train.add_callback(generation_logger)

                    with mlflow.start_run(run_name="sdft", nested=True):
                        log_dataset_params(config.datasets.sdft, sdft_train)
                        sdft_train.train()

                    logger.info("Model evaluation after Self-distillation Fine-Tuning (SDFT)")
                    evaluate_model("sdft", model, tokenizer, config)

                if config.datasets.rl is not None:
                    logger.info("Starting Reinforcement Learning (RL) stage")
                    # SFTTrainer leaves output_router_logits on for MoE models, which breaks generation in GRPO
                    model.config.get_text_config().output_router_logits = False
                    dataset = load_dataset(config.datasets.rl)
                    dataset = dataset.map(to_chat_prompt)

                    training_args = GRPOConfig(
                        output_dir=str(output_dir / "checkpoints" / "rl"),
                        per_device_train_batch_size=config.rl.batch_size,
                        gradient_accumulation_steps=config.rl.gradient_accumulation_steps,
                        num_generations=config.rl.num_generations,
                        max_completion_length=config.rl.max_completion_length,
                        num_train_epochs=config.rl.num_train_epochs,
                        learning_rate=config.rl.learning_rate,
                        beta=config.rl.beta,
                        loss_type="bnpo",
                        top_k=None,  # use the model's generation config top_k, else the transformers default
                        logging_steps=config.logging_steps,
                        max_steps=config.max_steps,
                        optim=config.optim,
                        report_to="mlflow",
                        bf16=torch.cuda.is_bf16_supported(),
                        fp16=not torch.cuda.is_bf16_supported(),
                        disable_tqdm=True,  # ProgressCallback breaks in marimo notebooks
                        seed=config.rng_seed,
                    )
                    trainer = GRPOTrainer(
                        model=model,
                        processing_class=tokenizer,
                        reward_funcs=[reward_correct_code],
                        args=training_args,
                        train_dataset=dataset,
                    )

                    with mlflow.start_run(run_name=f"rl-{config.run_name}", nested=True):
                        mlflow.set_tag("stage", "rl")
                        log_dataset_params(config.datasets.rl, trainer)
                        trainer.train()

                    if should_evaluate(config, "rl"):
                        logger.info("Model evaluation after Reinforcement Learning (RL)")
                        evaluate_model("rl", model, tokenizer, config)

                if config.push_to_hub:
                    with rescale_adapter_scale(model, config.model.peft.adapter_scale):
                        upload_to_hub(model, processor, config)

            except Exception:
                logger.exception("Run failed")
                raise
            finally:
                # Send the Hydra job log to the tracking server
                log_file.flush()
                mlflow.log_text(log_path.read_text(), "train.log")
                if evals_dir.exists():
                    mlflow.log_artifact(shutil.make_archive(str(evals_dir), "zip", evals_dir))

    mlflow.end_run()


if __name__ == "__main__":
    main()
