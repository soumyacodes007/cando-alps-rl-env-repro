"""OpenEnv-compatible environment & HTTP server for ALPS-Bench (CANDO)."""

from __future__ import annotations

import copy
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .dataset import AlpsTask, filter_decontaminated, load_split
from .tools_cli import (
    init_grid_layout,
    inspect_instance,
    mutate_move,
    mutate_place,
    mutate_rotate,
)
from .verifier import compute_fast_cs, score_layout

# Errors an agent can cause with a bad action (unknown/fixed element id, missing or non-numeric
# arguments, illegal angle). They become an observation, never a crashed episode or server.
_ACTION_ERRORS = (KeyError, ValueError, TypeError, IndexError)


def compute_episode_reward(
    score_res: dict[str, Any],
    turns_used: int,
    max_turns: int = 20,
    bonus_weight: float = 0.1,
    call_cap: int = 30,
) -> float:
    """Unified reference-free reward across RL rollouts, OpenEnv, Dojo, and Harbor.

    reward = CS + 0.1 * clip(1 - turns_used / 30, 0, 1) (strictly gated on HCM == 1.0)
    Harbor's `reward.txt` is the bare CS (it cannot count turns); both share the CS scale.
    """
    del max_turns
    cs = float(score_res.get("cs", 0.0))
    hcm_score = float(score_res.get("hcm", {}).get("score", 0.0))
    if hcm_score < 1.0:
        return round(cs, 4)
    eff = min(1.0, max(0.0, 1.0 - max(0, int(turns_used)) / float(max(1, call_cap))))
    return round(cs + bonus_weight * eff, 4)


class ALPSBenchEnvironment:
    """Multi-turn spatial CAD optimization environment implementing OpenEnv TaskProvider."""

    SUPPORTS_CONCURRENT_SESSIONS = False

    def __init__(self, max_turns: int = 20) -> None:
        self.max_turns = max_turns
        val_all = load_split("val")
        test_all = load_split("test")
        raw_train = load_split("train")
        clean_train, _ = filter_decontaminated(raw_train, val_all + test_all)
        self._splits: dict[str, list[AlpsTask]] = {
            "train": clean_train,
            "val": val_all,
        }
        self._rng = random.Random(0)
        self._task: AlpsTask | None = None
        self._solution: dict[str, Any] | None = None
        self._turns: int = 0
        self._done: bool = False
        self._last_eval: dict[str, Any] | None = None
        self._reward: float = 0.0
        self._history: list[dict[str, Any]] = []

    def list_splits(self) -> list[str]:
        return sorted(self._splits.keys())

    def num_tasks(self, split: str) -> int:
        return len(self._splits[split])

    def get_task(self, split: str, index: int) -> dict[str, Any]:
        t = self._splits[split][index]
        return {
            "id": t.task_id,
            "layout_id": t.layout_id,
            "split": t.split,
            "index": index,
            "complexity": t.complexity,
            "num_elements": t.num_elements,
            "num_movable": t.num_movable,
            "site_area_m2": t.site_area_m2,
        }

    def reset(self, split: str = "val", index: int | None = None, seed: int | None = None) -> dict[str, Any]:
        if split not in self._splits:
            raise ValueError(f"Unknown split {split!r}; expected one of {self.list_splits()}")
        tasks = self._splits[split]
        if seed is not None:
            self._rng = random.Random(seed)
        chosen_idx = self._rng.randrange(len(tasks)) if index is None else (int(index) % len(tasks))
        self._task = tasks[chosen_idx]
        self._solution = init_grid_layout(self._task.constraints)
        self._turns = 0
        self._done = False
        self._reward = 0.0
        self._history = []
        self._last_eval = compute_fast_cs(self._solution, self._task.constraints)
        return {
            "observation": {
                "task": self.get_task(split, chosen_idx),
                "site": inspect_instance(self._task.constraints),
                "initial_fast_check": self._last_eval,
                "max_turns": self.max_turns,
            },
            "reward": 0.0,
            "done": False,
        }

    def state(self) -> dict[str, Any]:
        return {
            "task_id": self._task.task_id if self._task else None,
            "turns": self._turns,
            "max_turns": self.max_turns,
            "done": self._done,
            "reward": self._reward,
            "last_eval": self._last_eval,
            "history_len": len(self._history),
        }

    def _apply_action(self, act_type: str, action: dict[str, Any], obs: dict[str, Any]) -> None:
        assert self._task is not None and self._solution is not None
        cons = self._task.constraints
        if act_type == "inspect":
            obs["site"] = inspect_instance(cons)
        elif act_type == "init_grid":
            self._solution = init_grid_layout(cons)
            self._last_eval = compute_fast_cs(self._solution, cons)
            obs["fast_check"] = self._last_eval
        elif act_type == "place":
            self._solution = mutate_place(
                self._solution,
                cons,
                int(action["id"]),
                float(action["x"]),
                float(action["y"]),
                int(action.get("angle", 0)),
            )
            self._last_eval = compute_fast_cs(self._solution, cons)
            obs["fast_check"] = self._last_eval
        elif act_type == "move":
            self._solution = mutate_move(
                self._solution,
                cons,
                int(action["id"]),
                float(action["dx"]),
                float(action["dy"]),
            )
            self._last_eval = compute_fast_cs(self._solution, cons)
            obs["fast_check"] = self._last_eval
        elif act_type == "rotate":
            self._solution = mutate_rotate(
                self._solution,
                cons,
                int(action["id"]),
                int(action.get("angle", 90)),
            )
            self._last_eval = compute_fast_cs(self._solution, cons)
            obs["fast_check"] = self._last_eval
        elif act_type == "verify_fast":
            self._last_eval = compute_fast_cs(self._solution, cons)
            obs["fast_check"] = self._last_eval
        elif act_type in ("verify_full", "submit"):
            if act_type == "submit" and "solution" in action:
                # Any JSON value is accepted; malformed layouts score 0 via check_submission.
                self._solution = copy.deepcopy(action["solution"])
            full = score_layout(self._solution, cons, ground_truth=None)
            self._last_eval = full
            obs["full_check"] = full
            if act_type == "submit":
                self._done = True
                self._reward = compute_episode_reward(full, self._turns, self.max_turns)
        else:
            obs["error"] = f"Unknown action type: {act_type!r}"

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        if self._task is None or self._solution is None:
            raise RuntimeError("Call reset() before step()")
        if self._done:
            return {"observation": {"status": "already_done"}, "reward": self._reward, "done": True}
        if not isinstance(action, dict):
            action = {"type": "__invalid__"}

        self._turns += 1
        act_type = str(action.get("type", "verify_fast"))
        cons = self._task.constraints
        obs: dict[str, Any] = {"action": act_type, "turn": self._turns}

        try:
            self._apply_action(act_type, action, obs)
        except _ACTION_ERRORS as exc:
            # The layout is unchanged; the agent sees why the action failed and can retry.
            obs["error"] = f"{type(exc).__name__}: {exc}"

        if not self._done and self._turns >= self.max_turns:
            full = score_layout(self._solution, cons, ground_truth=None)
            self._last_eval = full
            obs["full_check"] = full
            obs["truncated_at_max_turns"] = True
            self._done = True
            self._reward = compute_episode_reward(full, self._turns, self.max_turns)

        self._history.append({"turn": self._turns, "action": act_type, "done": self._done, "error": "error" in obs})
        return {"observation": obs, "reward": self._reward, "done": self._done}


def make_http_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Build a lightweight HTTP/JSON OpenEnv server without external dependencies.

    The environment is single-session (`SUPPORTS_CONCURRENT_SESSIONS = False`), so requests are
    serialised with a lock; bad requests get a 400 JSON error instead of a dropped connection.
    """
    env = ALPSBenchEnvironment()
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            with lock:
                if self.path == "/health":
                    self._send(200, {"status": "ok"})
                elif self.path == "/splits":
                    self._send(200, {"splits": env.list_splits(), "counts": {s: env.num_tasks(s) for s in env.list_splits()}})
                elif self.path == "/state":
                    self._send(200, env.state())
                else:
                    self._send(404, {"error": f"Unknown route {self.path}"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("request body must be a JSON object")
            except (ValueError, UnicodeDecodeError) as exc:
                self._send(400, {"error": f"Invalid JSON body: {exc}"})
                return
            with lock:
                try:
                    if self.path == "/reset":
                        allowed = {k: data[k] for k in ("split", "index", "seed") if k in data}
                        self._send(200, env.reset(**allowed))
                    elif self.path == "/step":
                        self._send(200, env.step(data))
                    else:
                        self._send(404, {"error": f"Unknown route {self.path}"})
                except (RuntimeError, ValueError, TypeError) as exc:
                    self._send(400, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    return ThreadingHTTPServer((host, port), _Handler)


if __name__ == "__main__":
    srv = make_http_server()
    print("Serving ALPSBench OpenEnv server on http://127.0.0.1:8765")
    srv.serve_forever()
