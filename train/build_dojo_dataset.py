"""Build the single-shot Modal Dojo dataset (`instruction`, `constraints_json`) from ALPS-Bench.

Writes JSONL files locally; uploading them to a Hugging Face dataset repo is a separate,
explicit step (`huggingface-cli upload <repo> artifacts/dojo_dataset --repo-type dataset`).
Train rows come from the decontaminated train split only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cando_harness.dataset import AlpsTask, filter_decontaminated, load_split  # noqa: E402

PROMPT = """You are designing an operational facility layout.

Instance (fixed site elements carry polygons; movable elements list class, width and height):
{instance}

Return ONLY a JSON object of the form
{{"elements": [{{"id": <int>, "class": <str>, "polygon": [[x, y], [x, y], [x, y], [x, y]]}}, ...]}}
containing exactly one rectangle per movable element (same class counts, the listed width/height,
any rotation), fully inside the Layout Polygon, with no overlaps, leaving vehicle routes from every
Entrance to every Exit. Fixed elements may be omitted; they are always taken from the instance."""


def to_row(task: AlpsTask) -> dict[str, str]:
    instance = json.dumps(task.constraints, separators=(",", ":"))
    return {"task_id": task.task_id, "instruction": PROMPT.format(instance=instance), "constraints_json": instance}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Modal Dojo JSONL dataset for ALPS-Bench")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "dojo_dataset")
    p.add_argument("--max-elements", type=int, default=None, help="Optional cap on elements per task")
    args = p.parse_args(argv)

    val = load_split("val")
    train, dropped = filter_decontaminated(load_split("train"), val + load_split("test"))
    if args.max_elements is not None:
        train = [t for t in train if t.num_elements <= args.max_elements]
        val = [t for t in val if t.num_elements <= args.max_elements]

    args.out.mkdir(parents=True, exist_ok=True)
    for name, tasks in (("train", train), ("validation", val)):
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for t in tasks:
                fh.write(json.dumps(to_row(t)) + "\n")
    print(json.dumps({"out": str(args.out), "train": len(train), "validation": len(val), "dropped": dropped}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
