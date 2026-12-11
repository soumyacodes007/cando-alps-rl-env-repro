"""Budget-safe 1-GPU Spindle Multi-LoRA config for Qwen/Qwen3.5-4B (~$7.90/hr 2x H100).

Overrides Spindle's default 4-GPU replication (`_qwen35_lora_32k`) down to:
- 1x H100 trainer holding up to 4 concurrent LoRA clients (`hermes`, `pi`, `opencode`, + ablation)
- 1x H100 autoscaling SGLang Stitch inference pool with `inference_min_replicas = 0`
  (scale-to-zero when idle, max_loaded_loras = 4).
"""

try:
    from spindle.configs.qwen35_4b_lora_32k import Config as BaseConfig
except ImportError:  # Allows importing/inspecting config locally without spindle installed
    class BaseConfig:  # type: ignore[no-redef]
        overrides: dict = {}


class Config(BaseConfig):
    name = "alps-qwen35-4b-multilora-1gpu"
    model = "Qwen/Qwen3.5-4B"
    max_context_length = 16384

    # Single shared GPU node (~$3.95/hr H100 active) instead of B200 / 4x GPU default
    trainer_gpu = "H100"
    trainer_gpus_per_node = 1
    trainer_cpu = 16
    trainer_memory_mib = 65536
    trainer_max_clients_per_instance = 4

    # Autoscaling Stitch Multi-LoRA inference pool (scales to 0 when idle!)
    inference_gpu = "H100"
    inference_gpus_per_node = 1
    inference_min_replicas = 0
    inference_max_replicas = 2
    inference_target_concurrency = 32

    overrides = {
        **getattr(BaseConfig, "overrides", {}),
        "miles_cfg.model_type": "qwen3.5-4B",
        "miles_cfg.tensor_model_parallel_size": 1,
        "miles_cfg.max_lora_slots": 4,
        "miles_cfg.max_lora_rank": 32,
        "miles_cfg.max_tokens_per_gpu": 16384,
        "miles_cfg.megatron_to_hf_mode": "raw",
        "miles_cfg.lora_type": "canonical_lora",
        "sglang_cfg.tp_size": 1,
        "sglang_cfg.max_loaded_loras": 4,
        "sglang_cfg.max_loras_per_batch": 4,
        "sglang_cfg.lora_backend": "csgmv",
        "sglang_cfg.max_running_requests": 32,
        # Spindle README: without these, the OpenAI endpoint returns reasoning and tool calls as
        # plain text in `content`, so hermes/pi/opencode would never see a structured tool call.
        "sglang_cfg.reasoning_parser": "qwen3",
        "sglang_cfg.tool_call_parser": "qwen3_coder",
    }


config = Config()
