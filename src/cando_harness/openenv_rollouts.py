"""OpenEnv `harbor rollout` integration: command building, result parsing, and GRPO grouping.

Mirrors OpenEnv's own training contract (`openenv.harbor.contract`):

* a result with `ok == False` or `reward is None` never reached the verifier: it is dropped,
  not scored 0 (OpenEnv: "`reward is None` means the verifier never ran, which is not a zero");
* `rollout_type == "eval"` results carry no token ids and are dropped;
* results with a `[FATAL` capture finding are dropped;
* only turns with `role == "agent"`, `discarded == False`, `trainable == True` and a non-empty
  completion are trained on, and an explicit `loss_mask` (prompt + completion) is honoured.

GRPO needs several rollouts of the same task, so `build_rollout_plan` runs every task
`k_repeats` times into separate files; `load_rollout_groups` groups them by `task_id`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from .capture import CapturedTrajectory, CapturedTurn

HARNESSES = ("hermes", "pi", "opencode")

# Every flag we pass must exist on `openenv harbor rollout` (checked against the OpenEnv source
# by tests/test_rollouts.py when OPENENV_SRC_DIR is set).
ROLLOUT_FLAGS_USED = frozenset(
    {"--llm-url", "--model", "--dataset", "--task-index", "-n", "--harness", "--sandbox", "--reward-key", "--out", "--env-file", "--expose"}
)


def thinking_off_guaranteed(model: str) -> bool:
    """OpenEnv's capture proxy forces `enable_thinking=False` only for model names containing `qwen3.5`."""
    return "qwen3.5" in (model or "").lower()


def build_rollout_command(
    *,
    llm_url: str,
    model: str,
    dataset: Path | str,
    out_file: Path,
    harness: str,
    task_index: int = 0,
    n_tasks: int = 1,
    sandbox: str = "modal",
    env_file: str | None = None,
    expose: str | None = None,
    openenv_bin: str = "openenv",
) -> list[str]:
    """One `openenv harbor rollout` invocation (n consecutive tasks, one rollout each)."""
    cmd = [
        openenv_bin,
        "harbor",
        "rollout",
        "--llm-url",
        llm_url,
        "--model",
        model,
        "--dataset",
        str(dataset),
        "--task-index",
        str(int(task_index)),
        "-n",
        str(int(n_tasks)),
        "--harness",
        harness,
        "--sandbox",
        sandbox,
        "--reward-key",
        "reward",
        "--out",
        str(out_file),
    ]
    if env_file:
        cmd += ["--env-file", env_file]
    if expose:
        cmd += ["--expose", expose]
    return cmd


def build_rollout_plan(
    *,
    llm_url: str,
    model: str,
    dataset: Path | str,
    out_dir: Path,
    harnesses: Iterable[str] = HARNESSES,
    task_index: int = 0,
    n_tasks: int = 10,
    k_repeats: int = 4,
    sandbox: str = "modal",
    env_file: str | None = None,
    expose: str | None = None,
) -> list[dict[str, Any]]:
    """Commands giving every task `k_repeats` rollouts per harness: out_dir/<harness>/rep<k>.json."""
    if k_repeats < 2:
        raise ValueError("k_repeats must be >= 2: a GRPO group of one rollout has zero advantage")
    plan: list[dict[str, Any]] = []
    for harness in harnesses:
        for k in range(k_repeats):
            out_file = Path(out_dir) / harness / f"rep{k}.json"
            cmd = build_rollout_command(
                llm_url=llm_url,
                model=model,
                dataset=dataset,
                out_file=out_file,
                harness=harness,
                task_index=task_index,
                n_tasks=n_tasks,
                sandbox=sandbox,
                env_file=env_file,
                expose=expose,
            )
            plan.append({"harness": harness, "repeat": k, "out_file": str(out_file), "cmd": cmd})
    return plan


def _iter_result_files(source: Path | str | Iterable[Path | str]) -> list[Path]:
    if isinstance(source, (str, Path)):
        sources = [Path(source)]
    else:
        sources = [Path(s) for s in source]
    files: list[Path] = []
    for src in sources:
        if src.is_dir():
            files.extend(sorted(src.rglob("*.json")))
        elif src.is_file():
            files.append(src)
        else:
            raise FileNotFoundError(f"rollout source does not exist: {src}")
    return files


def _new_stats() -> dict[str, int]:
    return {
        "files": 0,
        "results": 0,
        "kept": 0,
        "skipped_failed_or_unverified": 0,
        "skipped_eval_only": 0,
        "skipped_fatal_findings": 0,
        "skipped_no_trainable_turns": 0,
        "turns_kept": 0,
        "turns_skipped": 0,
    }


def _parse_turn(t_raw: dict[str, Any], where: str) -> CapturedTurn | None:
    for key in ("prompt_token_ids", "completion_token_ids", "per_token_logps"):
        if key not in t_raw:
            raise ValueError(f"{where} missing required {key!r} (no dummy defaults allowed)")
    if (
        t_raw.get("role", "agent") != "agent"
        or bool(t_raw.get("discarded", False))
        or not bool(t_raw.get("trainable", True))
        or not t_raw["completion_token_ids"]
    ):
        return None
    p_ids = [int(x) for x in t_raw["prompt_token_ids"]]
    c_ids = [int(x) for x in t_raw["completion_token_ids"]]
    lps = [float(x) for x in t_raw["per_token_logps"]]
    if len(lps) != len(c_ids):
        raise ValueError(f"{where}: per_token_logps has {len(lps)} entries for {len(c_ids)} completion tokens")
    comp_mask: list[int] | None = None
    raw_mask = t_raw.get("loss_mask")
    if raw_mask is not None:
        if len(raw_mask) != len(p_ids) + len(c_ids):
            raise ValueError(f"{where}: loss_mask must cover prompt plus completion")
        if any(type(m) is not int or m not in (0, 1) for m in raw_mask):
            raise ValueError(f"{where}: loss_mask must contain only integer 0 or 1")
        if any(raw_mask[: len(p_ids)]):
            raise ValueError(f"{where}: loss_mask marks prompt tokens as trainable")
        comp_mask = list(raw_mask[len(p_ids) :])
        if not any(comp_mask):
            return None
    return CapturedTurn(
        prompt_token_ids=p_ids,
        completion_token_ids=c_ids,
        per_token_logps=lps,
        discarded=False,
        thinking_enabled=bool(t_raw.get("thinking_enabled", False)),
        completion_loss_mask=comp_mask,
    )


def parse_rollout_result(row: dict[str, Any], harness: str, where: str, stats: dict[str, int]) -> CapturedTrajectory | None:
    """Convert one OpenEnv `HarborRolloutResult` dict into a trajectory, or None if it must be skipped."""
    stats["results"] += 1
    for req_key in ("task_id", "turns"):
        if req_key not in row:
            raise ValueError(f"{where} missing required key {req_key!r}")
    if row.get("ok", True) is False or row.get("reward") is None:
        stats["skipped_failed_or_unverified"] += 1
        return None
    if row.get("rollout_type", "train") == "eval":
        stats["skipped_eval_only"] += 1
        return None
    if any("[FATAL" in str(f) for f in row.get("findings", []) or []):
        stats["skipped_fatal_findings"] += 1
        return None

    turns: list[CapturedTurn] = []
    for t_idx, t_raw in enumerate(row["turns"]):
        turn = _parse_turn(t_raw, f"{where} turn {t_idx}")
        if turn is None:
            stats["turns_skipped"] += 1
        else:
            turns.append(turn)
            stats["turns_kept"] += 1
    if not turns:
        stats["skipped_no_trainable_turns"] += 1
        return None

    rewards = row.get("rewards") or {}
    reward = float(row["reward"])
    stats["kept"] += 1
    return CapturedTrajectory(
        task_id=str(row["task_id"]),
        harness=harness,
        turns=turns,
        reward=reward,
        cs=float(rewards.get("cs", row.get("cs", reward))),
        agg=float(rewards.get("agg", row.get("agg", reward))),
        strict_pass=bool(rewards.get("strict_pass", row.get("strict_pass", False))),
        tool_calls=int(row.get("tool_calls", row.get("n_turns", len(turns)))),
        thinking_enabled=bool(row.get("thinking_enabled", False)),
        truncated=bool(row.get("truncated", False) or int(row.get("budget_stop_count", 0) or 0) > 0),
    )


def load_rollout_groups(
    source: Path | str | Iterable[Path | str],
    harness: str,
    stats: dict[str, int] | None = None,
) -> list[list[CapturedTrajectory]]:
    """Load OpenEnv rollout JSON (files or directories) and group trajectories by `task_id`."""
    st = stats if stats is not None else _new_stats()
    for key, val in _new_stats().items():
        st.setdefault(key, val)
    by_task: dict[str, list[CapturedTrajectory]] = defaultdict(list)
    for path in _iter_result_files(source):
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        st["files"] += 1
        for idx, row in enumerate(items):
            if not isinstance(row, dict) or "turns" not in row:
                continue  # a directory can hold other JSON (e.g. a run summary)
            traj = parse_rollout_result(row, harness, f"{path} row {idx}", st)
            if traj is not None:
                by_task[traj.task_id].append(traj)
    return [grp for _, grp in sorted(by_task.items()) if grp]


def sampler_model_name(sampler: Any) -> str:
    """Best-effort model id for a Tinker/Spindle sampler checkpoint (resolves futures, prefers `.path`).

    The exact id an OpenAI-compatible Spindle endpoint expects for a LoRA sampler checkpoint must be
    confirmed against the deployed server; override with `model_from_sampler` if it differs.
    """
    if hasattr(sampler, "result") and callable(sampler.result):
        sampler = sampler.result()
    for attr in ("path", "model_path", "name"):
        val = getattr(sampler, attr, None)
        if isinstance(val, str) and val:
            return val
    return str(sampler)


def make_openenv_rollout_fn(
    *,
    llm_url: str,
    dataset: Path | str,
    out_dir: Path,
    task_indices: list[int],
    k_repeats: int = 4,
    groups_per_step: int = 1,
    sandbox: str = "modal",
    env_file: str | None = None,
    expose: str | None = None,
    base_model: str | None = None,
    model_from_sampler: Callable[[Any], str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> Callable[[int, str, Any, int], list[CapturedTrajectory]]:
    """Online GRPO rollouts: each call runs one task `k_repeats` times with the current sampler weights.

    Step `s`, group `g` uses `task_indices[((s - 1) * groups_per_step + g) % len(task_indices)]`.
    With `base_model`, the model id is Spindle's `<base model>;<tinker:// sampler path>` form (Spindle
    README, "Use an OpenAI client"), which also lets OpenEnv recognise Qwen3.5 and request
    thinking off; route `llm_url` through `cando_harness.spindle_relay` so that request survives.
    """
    if model_from_sampler is None:
        def model_from_sampler(sampler: Any) -> str:
            path = sampler_model_name(sampler)
            return f"{base_model};{path}" if base_model and path.startswith("tinker://") else path
    if not task_indices:
        raise ValueError("task_indices must be non-empty")
    if k_repeats < 2:
        raise ValueError("k_repeats must be >= 2 for GRPO")
    gps = max(1, int(groups_per_step))
    warned: set[str] = set()

    def rollout_fn(step: int, harness: str, sampler: Any, group_offset: int = 0) -> list[CapturedTrajectory]:
        cursor = (step - 1) * gps + group_offset
        task_index = task_indices[cursor % len(task_indices)]
        model = model_from_sampler(sampler)
        if not thinking_off_guaranteed(model) and "thinking" not in warned:
            warned.add("thinking")
            print(
                f"WARNING: sampler model id {model!r} does not contain 'qwen3.5'; OpenEnv forces thinking off "
                "only for such ids (unless the endpoint reports a Qwen3.5 served model). Check the first "
                "online rollouts for <think> content, or pass model_from_sampler to map the id.",
                file=sys.stderr,
            )
        files: list[Path] = []
        for k in range(k_repeats):
            out_file = Path(out_dir) / f"step{step:04d}" / harness / f"g{group_offset}_rep{k}.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            cmd = build_rollout_command(
                llm_url=llm_url,
                model=model,
                dataset=dataset,
                out_file=out_file,
                harness=harness,
                task_index=task_index,
                n_tasks=1,
                sandbox=sandbox,
                env_file=env_file,
                expose=expose,
            )
            runner(cmd, check=False)  # OpenEnv exits 1 when any rollout failed but still writes --out
            if out_file.exists():
                files.append(out_file)
        if not files:
            return []
        groups = load_rollout_groups(files, harness)
        return max(groups, key=len) if groups else []

    return rollout_fn
