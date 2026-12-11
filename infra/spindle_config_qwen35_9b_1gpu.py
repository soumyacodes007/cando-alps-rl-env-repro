"""Budget-safe 1-GPU Spindle Multi-LoRA config for Qwen/Qwen3.5-9B (+ DFlash speculative drafting).

Uses 1x H100 trainer + 1x H100 Stitch sampler with scale-to-zero (`min_replicas=0`)
so active Multi-LoRA RL runs at ~$7.90/hr (~8.4 hrs on $66 leftover Modal credits).
"""

try:
    from spindle.configs.qwen35_9b_instruct_lora_16k import Config as BaseConfig
except ImportError:
    class BaseConfig:  # type: ignore[no-redef]
        overrides: dict = {}


class Config(BaseConfig):
    name = "alps-qwen35-9b-multilora-1gpu"
    model = "Qwen/Qwen3.5-9B"
    max_context_length = 16384

    trainer_gpu = "H100"
    trainer_gpus_per_node = 1
    trainer_max_clients_per_instance = 4

    inference_gpu = "H100"
    inference_gpus_per_node = 1
    inference_min_replicas = 0
    inference_max_replicas = 2
    inference_draft_model = "modal-labs/Qwen3.5-9B-DFlash"
    inference_draft_model_revision = "28407c638832073e50f1aacd89e1d15a288b7b1c"

    overrides = {
        **getattr(BaseConfig, "overrides", {}),
        "miles_cfg.tensor_model_parallel_size": 1,
        "miles_cfg.max_lora_slots": 4,
        "miles_cfg.max_lora_rank": 16,
        "miles_cfg.megatron_to_hf_mode": "raw",
        "miles_cfg.lora_type": "canonical_lora",
        "sglang_cfg.max_loaded_loras": 4,
        "sglang_cfg.max_loras_per_batch": 4,
        # Spindle README: needed for structured reasoning/tool calls on the OpenAI endpoint.
        "sglang_cfg.reasoning_parser": "qwen3",
        "sglang_cfg.tool_call_parser": "qwen3_coder",
    }


config = Config()
