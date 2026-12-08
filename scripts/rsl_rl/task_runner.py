# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import ast
import datetime as _datetime
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Tuple

import yaml


@dataclass(frozen=True)
class SweepAxis:
    values: List[float | None]


@dataclass(frozen=True)
class TaskSpec:
    """One stage of a sequential (continuous) training sweep."""

    task: str
    name: str
    extra_args: tuple[str, ...] = ()
    max_iterations: int | None = None
    checkpoint: str | None = None
    checkpoint_search: dict[str, Any] | None = field(default=None, compare=False)
    # "block": skip the stage when no resume checkpoint is found, "scratch": train it from scratch.
    if_no_checkpoint: str = "block"


@dataclass(frozen=True)
class SweepEntry:
    index: int
    task_pos: int
    task_spec: TaskSpec
    effort: float | None
    velocity: float | None
    run_name: str


def _is_wsl() -> bool:
    return bool(os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _to_cmd_path(path: Path) -> str:
    return path.as_posix() if _is_wsl() else str(path)


def _current_python_has_isaacsim() -> bool:
    return importlib.util.find_spec("isaacsim") is not None


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_limit_dicts(joint_keys: List[str]) -> Tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    import re

    cfg_path = (
        _repo_root()
        / "source"
        / "isaaclab_k1_locomotion"
        / "isaaclab_k1_locomotion"
        / "tasks"
        / "manager_based"
        / "locomotion"
        / "rough_env_cfg.py"
    )
    if not cfg_path.exists():
        raise RuntimeError(f"Config file not found for defaults: {cfg_path}")

    text = cfg_path.read_text(encoding="utf-8")

    def _extract_dict(limit_name: str) -> dict[str, float]:
        pattern = rf"{limit_name}\s*=\s*(\{{.*?\}})"
        match = re.search(pattern, text, flags=re.DOTALL)
        if not match:
            raise RuntimeError(f"Missing {limit_name} in {cfg_path}.")
        parsed = ast.literal_eval(match.group(1))
        if not isinstance(parsed, dict):
            raise RuntimeError(f"{limit_name} is not a dict in {cfg_path}.")
        return {str(k): float(v) for k, v in parsed.items()}

    effort_dict = _extract_dict("effort_limit")
    velocity_dict = _extract_dict("velocity_limit")

    missing = [key for key in joint_keys if key not in effort_dict or key not in velocity_dict]
    if missing:
        raise RuntimeError(f"Missing defaults for keys {missing} in {cfg_path}.")

    default_effort = {key: effort_dict[key] for key in joint_keys}
    default_velocity = {key: velocity_dict[key] for key in joint_keys}
    return default_effort, default_velocity, effort_dict, velocity_dict


def _build_axis(axis_cfg: dict[str, Any], default_end: float) -> SweepAxis:
    if "values" in axis_cfg:
        values = [float(v) for v in axis_cfg["values"]]
        if not values:
            raise ValueError("Sweep axis 'values' must not be empty.")
        return SweepAxis(values=values)

    start = float(axis_cfg["start"])
    step = float(axis_cfg["step"])
    end_raw = axis_cfg["end"]
    end = default_end if isinstance(end_raw, str) and end_raw.lower() == "default" else float(end_raw)

    if step <= 0:
        raise ValueError("Sweep axis 'step' must be > 0.")
    if start > end:
        raise ValueError("Sweep axis 'start' must be <= 'end'.")

    values: List[float] = []
    current = start
    while current <= end + 1e-9:
        values.append(round(current, 6))
        current += step
    if abs(values[-1] - end) > 1e-9:
        values.append(round(end, 6))
    return SweepAxis(values=values)


def _build_effort_axis(axis_cfg: dict[str, Any], default_end: float) -> SweepAxis:
    """Build effort sweep axis.

    Supports the standard start/step/end and the special pattern:
    start -> (start + first_step) -> then +step_after_first repeatedly.
    """
    if "values" in axis_cfg:
        return _build_axis(axis_cfg, default_end)

    start = float(axis_cfg["start"])
    end_raw = axis_cfg["end"]
    end = default_end if isinstance(end_raw, str) and end_raw.lower() == "default" else float(end_raw)
    first_step = float(axis_cfg.get("first_step", axis_cfg.get("step", 0.0)))
    step_after_first = float(axis_cfg.get("step_after_first", axis_cfg.get("step", 0.0)))

    if first_step <= 0 or step_after_first <= 0:
        raise ValueError("Effort sweep 'first_step' and 'step_after_first' (or 'step') must be > 0.")
    if start > end:
        raise ValueError("Sweep axis 'start' must be <= 'end'.")

    values: List[float] = [round(start, 6)]
    current = start

    if current < end - 1e-9:
        current += first_step
        if current <= end + 1e-9:
            values.append(round(current, 6))

    while current + step_after_first <= end + 1e-9:
        current += step_after_first
        values.append(round(current, 6))

    if abs(values[-1] - end) > 1e-9:
        values.append(round(end, 6))

    unique_values: List[float] = []
    for value in values:
        if not unique_values or abs(unique_values[-1] - value) > 1e-9:
            unique_values.append(value)
    return SweepAxis(values=unique_values)


def _format_value(value: float | None) -> str:
    if value is None:
        return "default"
    return f"{value:g}".replace(".", "p")


def _build_run_name(
    base: dict[str, Any],
    effort: float | None,
    velocity: float | None,
    task_name: str = "",
    multi_task: bool = False,
) -> str:
    run_name_format = base.get("run_name_format", "knee_eff{effort}_vel{velocity}")
    run_name = run_name_format.format(
        effort=_format_value(effort), velocity=_format_value(velocity), task=task_name
    )
    # With several tasks the same effort/velocity would otherwise collide on run_name.
    if multi_task and "{task}" not in run_name_format:
        run_name = f"{task_name}_{run_name}"
    return run_name


def _default_task_name(task: str) -> str:
    name = re.sub(r"^Isaac-", "", task)
    name = re.sub(r"-v\d+$", "", name)
    name = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()
    return name or "task"


def _build_task_specs(base: dict[str, Any], sweep: dict[str, Any]) -> list[TaskSpec]:
    """Build the ordered task list. Without sweep.tasks, base.task is the only stage."""
    raw_tasks = sweep.get("tasks")
    if not raw_tasks:
        if "task" not in base:
            raise RuntimeError("base.task (or sweep.tasks) is required in the config.")
        return [TaskSpec(task=str(base["task"]), name=_default_task_name(str(base["task"])))]
    if not isinstance(raw_tasks, list):
        raise RuntimeError("sweep.tasks must be a list.")

    specs: list[TaskSpec] = []
    for item in raw_tasks:
        if isinstance(item, str):
            item = {"task": item}
        if not isinstance(item, dict) or not item.get("task"):
            raise RuntimeError(f"Each sweep.tasks entry needs a 'task' key: {item!r}")
        extra_args = item.get("extra_args") or []
        if not isinstance(extra_args, list):
            raise RuntimeError(f"sweep.tasks[].extra_args must be a list: {item!r}")
        max_iterations = item.get("max_iterations")
        checkpoint_search = item.get("checkpoint_search")
        if checkpoint_search is not None:
            if not isinstance(checkpoint_search, dict) or not checkpoint_search.get("dirs"):
                raise RuntimeError(f"sweep.tasks[].checkpoint_search needs a 'dirs' list: {item!r}")
            if isinstance(checkpoint_search["dirs"], str):
                checkpoint_search = {**checkpoint_search, "dirs": [checkpoint_search["dirs"]]}
        if_no_checkpoint = str(item.get("if_no_checkpoint", "block")).lower()
        if if_no_checkpoint not in {"block", "scratch"}:
            raise RuntimeError(f"sweep.tasks[].if_no_checkpoint must be 'block' or 'scratch': {item!r}")
        specs.append(
            TaskSpec(
                task=str(item["task"]),
                name=str(item.get("name") or _default_task_name(str(item["task"]))),
                extra_args=tuple(str(arg) for arg in extra_args),
                max_iterations=int(max_iterations) if max_iterations is not None else None,
                checkpoint=str(item["checkpoint"]) if item.get("checkpoint") else None,
                checkpoint_search=checkpoint_search,
                if_no_checkpoint=if_no_checkpoint,
            )
        )
    names = [spec.name for spec in specs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise RuntimeError(f"sweep.tasks names must be unique (duplicates: {duplicates}).")
    return specs


def _build_sweep_entries(
    base: dict[str, Any],
    task_specs: list[TaskSpec],
    effort_axis: SweepAxis,
    velocity_axis: SweepAxis,
    multi_task: bool,
) -> list[SweepEntry]:
    """Order: effort -> velocity -> task, so the stages of one limit combo run back-to-back."""
    entries: list[SweepEntry] = []
    for effort in effort_axis.values:
        for velocity in velocity_axis.values:
            for task_pos, spec in enumerate(task_specs):
                entries.append(
                    SweepEntry(
                        index=len(entries),
                        task_pos=task_pos,
                        task_spec=spec,
                        effort=effort,
                        velocity=velocity,
                        run_name=_build_run_name(base, effort, velocity, spec.name, multi_task),
                    )
                )
    return entries


def _execution_entries(entries: list[SweepEntry], order: str) -> list[SweepEntry]:
    """Keep stable indexes and task stages while ordering the limit combinations."""
    if order == "ascending":
        return entries
    if order != "descending":
        raise ValueError("execution_order must be 'ascending' or 'descending'.")
    return sorted(
        entries,
        key=lambda entry: (
            entry.effort if entry.effort is not None else float("-inf"),
            entry.velocity if entry.velocity is not None else float("-inf"),
            -entry.task_pos,
        ),
        reverse=True,
    )


def _train_log_root(base: dict[str, Any]) -> Path:
    experiment_name = base.get("experiment_name")
    if not experiment_name:
        raise RuntimeError("base.experiment_name is required for resume support.")
    return _repo_root() / "logs" / "rsl_rl" / str(experiment_name)


def _checkpoint_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"model_(\d+)\.pt$", path.name)
    number = int(match.group(1)) if match else -1
    return number, path.name


def _latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = sorted(run_dir.glob("model_*.pt"), key=_checkpoint_sort_key)
    return checkpoints[-1] if checkpoints else None


def _find_latest_train_run_dir(base: dict[str, Any], run_name: str) -> Path | None:
    log_root = _train_log_root(base)
    if not log_root.exists():
        return None
    candidates = [path for path in log_root.iterdir() if path.is_dir() and path.name.endswith(f"_{run_name}")]
    if not candidates:
        candidates = [path for path in log_root.iterdir() if path.is_dir() and path.name == run_name]
    if not candidates:
        return None
    return sorted(candidates, key=lambda path: path.stat().st_mtime)[-1]


def _infer_resume_spec_from_checkpoint(base: dict[str, Any], checkpoint_path: Path) -> dict[str, str]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.exists():
        raise RuntimeError(f"Resume checkpoint does not exist: {checkpoint_path}")
    if checkpoint_path.suffix != ".pt":
        raise RuntimeError(f"Resume checkpoint must be a .pt file: {checkpoint_path}")

    run_dir = checkpoint_path.parent
    log_root = _train_log_root(base).resolve()
    try:
        run_dir.relative_to(log_root)
    except ValueError as exc:
        raise RuntimeError(
            "Resume checkpoint must be inside the experiment log root used by train.py: "
            f"{log_root}. Got: {checkpoint_path}"
        ) from exc

    return {
        "checkpoint_path": str(checkpoint_path),
        "load_run": re.escape(run_dir.name) + "$",
        "checkpoint": re.escape(checkpoint_path.name) + "$",
        "source_run_dir": str(run_dir),
    }


def _infer_index_from_run_name(
    run_dir_name: str,
    base: dict[str, Any],
    sweep_entries: list[SweepEntry],
) -> int | None:
    for entry in sweep_entries:
        if run_dir_name == entry.run_name or run_dir_name.endswith(f"_{entry.run_name}"):
            return entry.index
    return None


def _state_template(
    cfg_path: Path,
    base: dict[str, Any],
    sweep_entries: list[SweepEntry],
    runner_log_root: Path,
) -> dict[str, Any]:
    now = _datetime.datetime.now().isoformat(timespec="seconds")
    return {
        "version": 1,
        "created_at": now,
        "updated_at": now,
        "config_path": str(cfg_path.resolve()),
        "experiment_name": base.get("experiment_name"),
        "train_log_root": str(_train_log_root(base).resolve()),
        "task_runner_log_root": str(runner_log_root.resolve()),
        "runs": [
            {
                "index": entry.index,
                "task": entry.task_spec.task,
                "task_name": entry.task_spec.name,
                "effort_limit": entry.effort,
                "velocity_limit": entry.velocity,
                "run_name": entry.run_name,
                "status": "pending",
                "attempts": 0,
                "train_log_dir": None,
                "latest_checkpoint": None,
                "last_log": None,
                "resume_from": None,
                "last_return_code": None,
            }
            for entry in sweep_entries
        ],
    }


def _load_state(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_state(state: dict[str, Any], state_path: Path) -> None:
    state["updated_at"] = _datetime.datetime.now().isoformat(timespec="seconds")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.write("\n")


def _resolve_resume_run_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = (_repo_root() / path).resolve()
    return path.resolve()


def _resolve_stage_checkpoint(template: str, entry: SweepEntry) -> tuple[Path | None, str]:
    """Resolve sweep.tasks[].checkpoint for one sweep entry.

    The template may contain {effort}/{velocity}/{task} and glob wildcards, and may point to a .pt
    file or a run directory. Among matching run directories, the one with the most trained checkpoint
    is used (newest wins ties), so aborted retries with only model_0.pt are not picked.
    Returns (checkpoint, resolved_pattern).
    """
    pattern = template.format(
        effort=_format_value(entry.effort), velocity=_format_value(entry.velocity), task=entry.task_spec.name
    )
    path = Path(pattern).expanduser()
    if not path.is_absolute():
        path = _repo_root() / path
    if any(ch in str(path) for ch in "*?["):
        anchor = Path(path.anchor)
        candidates = sorted(anchor.glob(str(path.relative_to(anchor))))
    else:
        candidates = [path] if path.exists() else []

    best: tuple[tuple[int, float], Path] | None = None
    for candidate in candidates:
        checkpoint = candidate if candidate.is_file() and candidate.suffix == ".pt" else None
        if checkpoint is None and candidate.is_dir():
            checkpoint = _latest_checkpoint(candidate)
        if checkpoint is None:
            continue
        key = (_checkpoint_sort_key(checkpoint)[0], checkpoint.stat().st_mtime)
        if best is None or key > best[0]:
            best = (key, checkpoint)
    return (best[1].resolve() if best is not None else None), str(path)


class _LenientYamlLoader(yaml.SafeLoader):
    """Loads IsaacLab params/env.yaml, turning python-specific tags into plain data."""


def _lenient_yaml_construct(loader: yaml.SafeLoader, _tag_suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_LenientYamlLoader.add_multi_constructor("", _lenient_yaml_construct)
_RUN_ENV_PARAMS_CACHE: dict[Path, dict[str, Any] | None] = {}


def _load_run_env_params(run_dir: Path) -> dict[str, Any] | None:
    if run_dir not in _RUN_ENV_PARAMS_CACHE:
        data: Any = None
        try:
            data = yaml.load((run_dir / "params" / "env.yaml").read_text(encoding="utf-8"), Loader=_LenientYamlLoader)
        except (OSError, yaml.YAMLError):
            pass
        _RUN_ENV_PARAMS_CACHE[run_dir] = data if isinstance(data, dict) else None
    return _RUN_ENV_PARAMS_CACHE[run_dir]


def _per_joint_value(value: Any, joint_key: str) -> float | None:
    if isinstance(value, dict):
        value = value.get(joint_key)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _run_actuator_value(params: dict[str, Any], joint_key: str, attr: str) -> float | None:
    """Value of an actuator attribute for joint_key as recorded in a run's env.yaml (*_sim limits win)."""
    actuators = ((params.get("scene") or {}).get("robot") or {}).get("actuators") or {}
    for actuator in actuators.values():
        if not isinstance(actuator, dict) or joint_key not in (actuator.get("joint_names_expr") or []):
            continue
        if attr in ("effort_limit", "velocity_limit"):
            value = _per_joint_value(actuator.get(f"{attr}_sim"), joint_key)
            return value if value is not None else _per_joint_value(actuator.get(attr), joint_key)
        return _per_joint_value(actuator.get(attr), joint_key)
    return None


_MISSING = object()


def _env_param(params: dict[str, Any], dotted_key: str) -> Any:
    value: Any = params
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def _env_param_matches(actual: Any, expected: Any) -> bool:
    """null matches a missing/null value; numbers are compared with a tolerance; lists element-wise."""
    if expected is None:
        return actual is _MISSING or actual is None
    if actual is _MISSING:
        return False
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_env_param_matches(a, e) for a, e in zip(actual, expected))
        )
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return abs(float(actual) - float(expected)) <= 1e-6
        except (TypeError, ValueError):
            return False
    return actual == expected


def _search_stage_checkpoint(
    search: dict[str, Any],
    entry: SweepEntry,
    joint_keys: list[str],
    default_limits: tuple[dict[str, float], dict[str, float]],
) -> tuple[Path | None, str]:
    """Find the most trained checkpoint whose params/env.yaml matches the stage requirements.

    search keys: dirs (experiment log dirs), action_term (e.g. joint_effort = torque control),
    actuator ({attr: value} required for every joint key, e.g. stiffness: 0.0),
    match_limits (joint_keys effort/velocity limits must equal this sweep entry, default true),
    env_params ({dotted.key: value} that must match params/env.yaml, e.g. max_terrain_height: 0.1;
    null matches a missing or null entry),
    env_params_exist ([dotted.key] that must exist and be non-null in params/env.yaml,
    e.g. rewards.foot_clearance.params.target_clearance).
    Returns (checkpoint, description of the criteria).
    """
    criteria: dict[str, float] = {}
    for attr, value in (search.get("actuator") or {}).items():
        criteria[str(attr)] = float(value)
    if search.get("match_limits", True):
        default_effort, default_velocity = default_limits
        for attr, value, defaults in (
            ("effort_limit", entry.effort, default_effort),
            ("velocity_limit", entry.velocity, default_velocity),
        ):
            if value is not None:
                criteria[attr] = float(value)
            elif defaults:
                criteria[attr] = max(defaults.values())
    action_term = search.get("action_term")
    env_params = search.get("env_params") or {}
    if not isinstance(env_params, dict):
        raise RuntimeError(f"checkpoint_search.env_params must be a mapping: {env_params!r}")
    description = f"dirs={search['dirs']}, action_term={action_term}, {joint_keys} {criteria}"
    if env_params:
        description += f", env_params={env_params}"
    env_params_exist = search.get("env_params_exist") or []
    if isinstance(env_params_exist, str):
        env_params_exist = [env_params_exist]
    if not isinstance(env_params_exist, list):
        raise RuntimeError(f"checkpoint_search.env_params_exist must be a list: {env_params_exist!r}")
    if env_params_exist:
        description += f", env_params_exist={env_params_exist}"

    best: tuple[tuple[int, float], Path] | None = None
    for dir_str in search["dirs"]:
        root = Path(dir_str).expanduser()
        if not root.is_absolute():
            root = _repo_root() / root
        if not root.is_dir():
            continue
        for run_dir in root.iterdir():
            if not run_dir.is_dir():
                continue
            checkpoint = _latest_checkpoint(run_dir)
            if checkpoint is None:
                continue
            params = _load_run_env_params(run_dir)
            if params is None:
                continue
            if action_term and action_term not in (params.get("actions") or {}):
                continue
            if any(
                (actual := _run_actuator_value(params, key, attr)) is None or abs(actual - expected) > 1e-6
                for key in joint_keys
                for attr, expected in criteria.items()
            ):
                continue
            if not all(_env_param_matches(_env_param(params, key), value) for key, value in env_params.items()):
                continue
            if any(_env_param(params, str(key)) in (_MISSING, None) for key in env_params_exist):
                continue
            rank = (_checkpoint_sort_key(checkpoint)[0], checkpoint.stat().st_mtime)
            if best is None or rank > best[0]:
                best = (rank, checkpoint)
    return (best[1].resolve() if best is not None else None), description


def _state_path_from_resume_run(path: Path) -> Path | None:
    if path.is_file() and path.name.endswith(".json"):
        return path
    if path.is_dir():
        candidate = path / "task_runner_state.json"
        if candidate.exists():
            return candidate
    return None


def _resume_checkpoint_from_run(path: Path) -> Path | None:
    if path.is_file() and path.suffix == ".pt":
        return path
    if path.is_dir():
        direct = _latest_checkpoint(path)
        if direct is not None:
            return direct
        child_checkpoints = sorted(path.glob("*/model_*.pt"), key=lambda p: (p.parent.stat().st_mtime, _checkpoint_sort_key(p)))
        if child_checkpoints:
            return child_checkpoints[-1]
    return None


def _state_run(state: dict[str, Any], index: int) -> dict[str, Any]:
    for run in state["runs"]:
        if int(run["index"]) == index:
            return run
    raise RuntimeError(f"Missing index {index} in task_runner state.")


def _completed_indexes_path(base: dict[str, Any]) -> Path:
    configured = base.get("completed_indexes_file")
    if configured:
        path = Path(str(configured))
        if not path.is_absolute():
            path = (_repo_root() / path).resolve()
        return path
    return _train_log_root(base) / "completed_indexes.json"


def _load_completed_indexes(path: Path) -> set[int]:
    if not path.exists():
        return set()
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return set()
    raw = data.get("completed", []) if isinstance(data, dict) else []
    completed: set[int] = set()
    for value in raw:
        try:
            completed.add(int(value))
        except Exception:
            continue
    return completed


def _save_completed_indexes(path: Path, completed: set[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"completed": sorted(completed)}
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _parse_index_ranges(raw: Any, max_index: int) -> set[int]:
    if raw is None:
        return set(range(max_index + 1))
    if isinstance(raw, str):
        tokens = [raw]
    elif isinstance(raw, list):
        tokens = [str(item) for item in raw]
    else:
        raise RuntimeError("index_ranges must be a string, list, or null.")

    merged = ",".join(token.strip() for token in tokens if token and str(token).strip())
    if not merged:
        return set(range(max_index + 1))

    indexes: set[int] = set()
    for part in merged.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
            if start > end:
                raise RuntimeError(f"Invalid index range: '{token}' (start > end)")
            for idx in range(start, end + 1):
                if 0 <= idx <= max_index:
                    indexes.add(idx)
        else:
            idx = int(token)
            if 0 <= idx <= max_index:
                indexes.add(idx)
    return indexes


def _ordered_from_set(values: set[int], ordered: list[int]) -> list[int]:
    return [value for value in ordered if value in values]


def _sync_state_with_existing_logs(
    state: dict[str, Any],
    base: dict[str, Any],
    sweep_entries: list[SweepEntry],
    skip_completed: bool,
    keep_pending_index: int | None = None,
) -> None:
    for entry in sweep_entries:
        index, run_name = entry.index, entry.run_name
        run = _state_run(state, index)
        latest_train_run = _find_latest_train_run_dir(base, run_name)
        if latest_train_run is None:
            continue
        latest_checkpoint = _latest_checkpoint(latest_train_run)
        run["train_log_dir"] = str(latest_train_run)
        run["latest_checkpoint"] = str(latest_checkpoint) if latest_checkpoint else None
        if (
            skip_completed
            and latest_checkpoint is not None
            and index != keep_pending_index
            and run.get("status") not in {"running"}
        ):
            run["status"] = "completed"


def _resume_spec_for_index(
    state: dict[str, Any],
    index: int,
    base: dict[str, Any],
    explicit_resume: dict[str, str] | None,
    explicit_resume_index: int | None,
    sweep_entries: list[SweepEntry] | None = None,
    chain_resume: bool = False,
    joint_keys: list[str] | None = None,
    default_limits: tuple[dict[str, float], dict[str, float]] = ({}, {}),
) -> tuple[dict[str, str] | None, str | None]:
    """Return (resume_spec, blocked_reason).

    Priority: CLI explicit resume > sweep.tasks[].checkpoint > sweep.tasks[].checkpoint_search
    > chain_resume (previous stage) > none. When the chosen source has no checkpoint the stage is
    blocked, unless sweep.tasks[].if_no_checkpoint is "scratch" (then it trains from scratch).
    """
    if explicit_resume is not None and (explicit_resume_index is None or explicit_resume_index == index):
        return explicit_resume, None
    if sweep_entries is None:
        return None, None

    entry = sweep_entries[index]
    spec = entry.task_spec
    missing_reason: str | None = None
    if spec.checkpoint:
        checkpoint_path, pattern = _resolve_stage_checkpoint(spec.checkpoint, entry)
        if checkpoint_path is not None:
            return {"checkpoint_path": str(checkpoint_path), "checkpoint": _to_cmd_path(checkpoint_path)}, None
        missing_reason = f"sweep.tasks[{spec.name}].checkpoint: no checkpoint found for {pattern}"
    elif spec.checkpoint_search:
        checkpoint_path, description = _search_stage_checkpoint(
            spec.checkpoint_search, entry, joint_keys or [], default_limits
        )
        if checkpoint_path is not None:
            return {"checkpoint_path": str(checkpoint_path), "checkpoint": _to_cmd_path(checkpoint_path)}, None
        missing_reason = f"sweep.tasks[{spec.name}].checkpoint_search: no run matched {description}"
    elif chain_resume and entry.task_pos > 0:
        parent = next(
            e
            for e in sweep_entries
            if e.task_pos == entry.task_pos - 1 and e.effort == entry.effort and e.velocity == entry.velocity
        )
        parent_run = _state_run(state, parent.index)
        parent_checkpoint: Path | None = None
        if parent_run.get("status") == "completed" and parent_run.get("latest_checkpoint"):
            candidate = Path(str(parent_run["latest_checkpoint"]))
            if candidate.is_file():
                parent_checkpoint = candidate
        if parent_checkpoint is None:
            parent_dir = _find_latest_train_run_dir(base, parent.run_name)
            parent_checkpoint = _latest_checkpoint(parent_dir) if parent_dir is not None else None
        if parent_checkpoint is not None and parent_run.get("status") not in {"failed", "blocked"}:
            parent_checkpoint = parent_checkpoint.resolve()
            return {
                "checkpoint_path": str(parent_checkpoint),
                "checkpoint": _to_cmd_path(parent_checkpoint),
                "chained_from_index": str(parent.index),
            }, None
        missing_reason = (
            f"chain_resume: previous stage [{parent.index}] {parent.run_name} has no usable checkpoint "
            f"(status={parent_run.get('status')})"
        )

    if missing_reason is not None and spec.if_no_checkpoint == "scratch":
        print(f"\n[{index}] {missing_reason} -> training from scratch (if_no_checkpoint: scratch)")
        return None, None
    return None, missing_reason


def _build_patch_code(
    effort_overrides: dict[str, float],
    velocity_overrides: dict[str, float],
    train_script: Path,
    repo_root: Path,
    patch_sim_limits: bool,
) -> str:
    import json

    effort_json = json.dumps(effort_overrides)
    velocity_json = json.dumps(velocity_overrides)
    train_path = str(train_script)
    repo_path = str(repo_root)
    isaaclab_path = str(repo_root.parent / "IsaacLab")
    patch_sim_limits_json = json.dumps(bool(patch_sim_limits))
    return "\n".join(
        [
            "import importlib",
            "import json",
            "import os",
            "import runpy",
            "import sys",
            "import types",
            f"repo_root = r\"{repo_path}\"",
            f"isaaclab_root = r\"{isaaclab_path}\"",
            f"train_path = r\"{train_path}\"",
            "train_dir = os.path.dirname(train_path)",
            "candidate_paths = [",
            "    repo_root,",
            "    os.path.join(repo_root, 'source'),",
            "    train_dir,",
            "    os.path.join(isaaclab_root, 'source', 'isaaclab'),",
            "    os.path.join(isaaclab_root, 'source', 'isaaclab_tasks'),",
            "    os.path.join(isaaclab_root, 'source', 'isaaclab_rl'),",
            "]",
            "for path in reversed(candidate_paths):",
            "    if os.path.isdir(path) and path not in sys.path:",
            "        sys.path.insert(0, path)",
            f"effort_over = json.loads({effort_json!r})",
            f"velocity_over = json.loads({velocity_json!r})",
            f"patch_sim_limits = json.loads({patch_sim_limits_json!r})",
            "print('[TASK_RUNNER] runpy.run_path setup complete')",
            "print(f'[TASK_RUNNER] train_path={train_path}')",
            "print(f'[TASK_RUNNER] effort_overrides={effort_over}')",
            "print(f'[TASK_RUNNER] velocity_overrides={velocity_over}')",
            "print(f'[TASK_RUNNER] patch_sim_limits={patch_sim_limits}')",
            "def _to_builtin(value):",
            "    try:",
            "        import torch",
            "        if isinstance(value, torch.Tensor):",
            "            data = value.detach().cpu()",
            "            if data.ndim >= 2:",
            "                data = data[0]",
            "            return data.tolist()",
            "    except Exception:",
            "        pass",
            "    return value",
            "def _fmt(value):",
            "    value = _to_builtin(value)",
            "    return repr(value)",
            "def _dump_cfg(label, env_cfg):",
            "    print(f'[TASK_RUNNER] {label}')",
            "    try:",
            "        legs = env_cfg.scene.robot.actuators['legs']",
            "        print(f'[TASK_RUNNER] env_cfg.scene.robot.actuators[\"legs\"]={legs!r}')",
            "        print(f'[TASK_RUNNER] legs.class_type={getattr(legs.class_type, \"__name__\", legs.class_type)}')",
            "        print(f'[TASK_RUNNER] legs.joint_names_expr={_fmt(legs.joint_names_expr)}')",
            "        print(f'[TASK_RUNNER] legs.effort_limit={_fmt(legs.effort_limit)}')",
            "        print(f'[TASK_RUNNER] legs.velocity_limit={_fmt(legs.velocity_limit)}')",
            "        print(f'[TASK_RUNNER] legs.effort_limit_sim={_fmt(legs.effort_limit_sim)}')",
            "        print(f'[TASK_RUNNER] legs.velocity_limit_sim={_fmt(legs.velocity_limit_sim)}')",
            "    except Exception as exc:",
            "        print(f'[TASK_RUNNER][WARN] cfg dump failed at {label}: {exc}')",
            "def _apply_overrides(env_cfg, source):",
            "    _dump_cfg(f'BEFORE PATCH ({source})', env_cfg)",
            "    legs = env_cfg.scene.robot.actuators['legs']",
            "    if legs.effort_limit is None or not isinstance(legs.effort_limit, dict):",
            "        legs.effort_limit = {}",
            "    if legs.velocity_limit is None or not isinstance(legs.velocity_limit, dict):",
            "        legs.velocity_limit = {}",
            "    for key, value in effort_over.items():",
            "        legs.effort_limit[key] = float(value)",
            "    for key, value in velocity_over.items():",
            "        legs.velocity_limit[key] = float(value)",
            "    if patch_sim_limits:",
            "        sim_effort = dict(legs.effort_limit) if isinstance(legs.effort_limit, dict) else {}",
            "        sim_velocity = dict(legs.velocity_limit) if isinstance(legs.velocity_limit, dict) else {}",
            "        if isinstance(legs.effort_limit_sim, dict):",
            "            sim_effort.update(legs.effort_limit_sim)",
            "        if isinstance(legs.velocity_limit_sim, dict):",
            "            sim_velocity.update(legs.velocity_limit_sim)",
            "        for key, value in effort_over.items():",
            "            sim_effort[key] = float(value)",
            "        for key, value in velocity_over.items():",
            "            sim_velocity[key] = float(value)",
            "        legs.effort_limit_sim = sim_effort",
            "        legs.velocity_limit_sim = sim_velocity",
            "    _dump_cfg(f'AFTER PATCH ({source})', env_cfg)",
            "def _tensor_row(value):",
            "    try:",
            "        data = value.detach().cpu()",
            "        if data.ndim >= 2:",
            "            data = data[0]",
            "        return data.tolist()",
            "    except Exception:",
            "        return value",
            "def _select(values, ids):",
            "    try:",
            "        row = _tensor_row(values)",
            "        return [row[int(i)] for i in ids]",
            "    except Exception as exc:",
            "        return f'<select failed: {exc}>'",
            "def _dump_runtime_env(env):",
            "    print('[TASK_RUNNER] RUNTIME ENV DUMP')",
            "    try:",
            "        unwrapped = getattr(env, 'unwrapped', env)",
            "        _dump_cfg('POST gym.make env.cfg', unwrapped.cfg)",
            "        robot = unwrapped.scene['robot']",
            "        legs = robot.actuators['legs']",
            "        print(f'[TASK_RUNNER] runtime resolved joint names (all)={robot.joint_names}')",
            "        matched_ids, matched_names = robot.find_joints(list(effort_over.keys()))",
            "        print(f'[TASK_RUNNER] runtime resolved joint names (target)={matched_names}')",
            "        print(f'[TASK_RUNNER] runtime target joint ids={matched_ids}')",
            "        print(f'[TASK_RUNNER] runtime legs.joint_names={legs.joint_names}')",
            "        print(f'[TASK_RUNNER] runtime legs.joint_indices={_fmt(legs.joint_indices)}')",
            "        print(f'[TASK_RUNNER] runtime legs.cfg.effort_limit={_fmt(legs.cfg.effort_limit)}')",
            "        print(f'[TASK_RUNNER] runtime legs.cfg.velocity_limit={_fmt(legs.cfg.velocity_limit)}')",
            "        print(f'[TASK_RUNNER] runtime legs.cfg.effort_limit_sim={_fmt(legs.cfg.effort_limit_sim)}')",
            "        print(f'[TASK_RUNNER] runtime legs.cfg.velocity_limit_sim={_fmt(legs.cfg.velocity_limit_sim)}')",
            "        print(f'[TASK_RUNNER] runtime legs.effort_limit row0={_fmt(legs.effort_limit)}')",
            "        print(f'[TASK_RUNNER] runtime legs.velocity_limit row0={_fmt(legs.velocity_limit)}')",
            "        print(f'[TASK_RUNNER] runtime legs.effort_limit_sim row0={_fmt(legs.effort_limit_sim)}')",
            "        print(f'[TASK_RUNNER] runtime legs.velocity_limit_sim row0={_fmt(legs.velocity_limit_sim)}')",
            "        print(f'[TASK_RUNNER] Knee_Pitch actuator effort_limit={_select(legs.effort_limit, [legs.joint_names.index(n) for n in matched_names if n in legs.joint_names])}')",
            "        print(f'[TASK_RUNNER] Knee_Pitch actuator velocity_limit={_select(legs.velocity_limit, [legs.joint_names.index(n) for n in matched_names if n in legs.joint_names])}')",
            "        print(f'[TASK_RUNNER] Knee_Pitch actuator effort_limit_sim={_select(legs.effort_limit_sim, [legs.joint_names.index(n) for n in matched_names if n in legs.joint_names])}')",
            "        print(f'[TASK_RUNNER] Knee_Pitch actuator velocity_limit_sim={_select(legs.velocity_limit_sim, [legs.joint_names.index(n) for n in matched_names if n in legs.joint_names])}')",
            "        print(f'[TASK_RUNNER] Knee_Pitch data.joint_effort_limits={_select(robot.data.joint_effort_limits, matched_ids)}')",
            "        print(f'[TASK_RUNNER] Knee_Pitch data.joint_vel_limits={_select(robot.data.joint_vel_limits, matched_ids)}')",
            "        print(f'[TASK_RUNNER] Knee_Pitch PhysX max_forces={_select(robot.root_physx_view.get_dof_max_forces(), matched_ids)}')",
            "        print(f'[TASK_RUNNER] Knee_Pitch PhysX max_velocities={_select(robot.root_physx_view.get_dof_max_velocities(), matched_ids)}')",
            "    except Exception as exc:",
            "        print(f'[TASK_RUNNER][WARN] runtime dump failed: {exc}')",
            "def _install_gym_make_probe():",
            "    try:",
            "        import gymnasium as gym",
            "    except Exception as exc:",
            "        print(f'[TASK_RUNNER][WARN] gym probe not installed: {exc}')",
            "        return",
            "    original_make = gym.make",
            "    def patched_make(*args, **kwargs):",
            "        print('[TASK_RUNNER] gym.make called')",
            "        env = original_make(*args, **kwargs)",
            "        _dump_runtime_env(env)",
            "        return env",
            "    gym.make = patched_make",
            "def _lazy_hydra_task_config(task_name, agent_cfg_entry_point):",
            "    sys.modules.pop('isaaclab_tasks.utils.hydra', None)",
            "    real = importlib.import_module('isaaclab_tasks.utils.hydra')",
            "    original_load_cfg = real.load_cfg_from_registry",
            "    def patched_load_cfg_from_registry(task_name, entry_point):",
            "        cfg = original_load_cfg(task_name, entry_point)",
            "        if entry_point == 'env_cfg_entry_point':",
            "            _apply_overrides(cfg, 'load_cfg_from_registry before ConfigStore')",
            "        return cfg",
            "    real.load_cfg_from_registry = patched_load_cfg_from_registry",
            "    _install_gym_make_probe()",
            "    print('[TASK_RUNNER] hydra_task_config patched before decorator returns')",
            "    return real.hydra_task_config(task_name, agent_cfg_entry_point)",
            "shim = types.ModuleType('isaaclab_tasks.utils.hydra')",
            "shim.hydra_task_config = _lazy_hydra_task_config",
            "sys.modules['isaaclab_tasks.utils.hydra'] = shim",
            "sys.argv[0] = train_path",
            "print('[TASK_RUNNER] runpy.run_path starting')",
            "runpy.run_path(train_path, run_name='__main__')",
        ]
    )


def _write_patch_script(code: str) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="k1_runner_patch_"))
    script_path = temp_dir / "run_train_patched.py"
    script_path.write_text(code, encoding="utf-8")
    return script_path


def _build_command(
    base: dict[str, Any],
    train_script: Path,
    effort: float | None,
    velocity: float | None,
    joint_keys: List[str],
    effort_dict: dict[str, float],
    velocity_dict: dict[str, float],
    resume_spec: dict[str, str] | None = None,
    entry: SweepEntry | None = None,
) -> List[str]:
    python_cmd = base.get("python_command", "python")
    if python_cmd == "auto":
        env_python = os.environ.get("ISAACSIM_PYTHON")
        if env_python:
            python_cmd = env_python
        elif _current_python_has_isaacsim():
            python_cmd = sys.executable
        else:
            isaac_path = os.environ.get("ISAAC_PATH")
            if isaac_path:
                candidate = Path(isaac_path) / "python.bat"
                if candidate.exists():
                    python_cmd = str(candidate)
                else:
                    candidate = Path(isaac_path) / "python.sh"
                    if candidate.exists():
                        python_cmd = str(candidate)
            isaaclab_root = _repo_root().parent / "IsaacLab"
            if _is_wsl():
                candidate = isaaclab_root / "_isaac_sim" / "python.sh"
            else:
                candidate = isaaclab_root / "_isaac_sim" / "python.bat"
            if candidate.exists():
                python_cmd = str(candidate)
    if python_cmd == "auto":
        python_cmd = "python"

    is_windows = os.name == "nt"
    cmd = shlex.split(python_cmd, posix=not is_windows)

    script_path = _to_cmd_path(train_script)
    cmd.append(script_path)
    task = entry.task_spec.task if entry is not None else base["task"]
    cmd += ["--task", task]
    if base.get("num_envs") is not None:
        cmd += ["--num_envs", str(base["num_envs"])]
    if base.get("headless", True):
        cmd.append("--headless")

    experiment_name = base.get("experiment_name")
    if experiment_name:
        cmd += ["--experiment_name", experiment_name]

    run_name = entry.run_name if entry is not None else _build_run_name(base, effort, velocity)
    cmd += ["--run_name", run_name]

    if resume_spec is not None:
        cmd.append("--resume")
        if resume_spec.get("load_run"):
            cmd += ["--load_run", str(resume_spec["load_run"])]
        cmd += ["--checkpoint", str(resume_spec["checkpoint"])]
    elif base.get("resume"):
        cmd.append("--resume")
        if base.get("load_run"):
            cmd += ["--load_run", str(base["load_run"])]
        if base.get("checkpoint"):
            cmd += ["--checkpoint", str(base["checkpoint"])]

    extra_args = base.get("extra_args") or []
    if not isinstance(extra_args, list):
        raise ValueError("base.extra_args must be a list.")
    cmd += [str(arg) for arg in extra_args]
    # Later args win in argparse: YAML base.extra_args < per-task settings < CLI overrides.
    if entry is not None:
        if entry.task_spec.max_iterations is not None:
            cmd += ["--max_iterations", str(entry.task_spec.max_iterations)]
        cmd += list(entry.task_spec.extra_args)
    cmd += [str(arg) for arg in (base.get("_cli_extra_args") or [])]

    override_mode = base.get("override_mode", "patched_register")
    if override_mode == "patched_register":
        if effort is None and velocity is None:
            # No limit sweep configured: run train.py as-is (keeps the env's own actuator limits).
            return cmd
        effort_over = {key: float(effort) for key in joint_keys} if effort is not None else {}
        velocity_over = {key: float(velocity) for key in joint_keys} if velocity is not None else {}
        patch_sim_limits = bool(base.get("patch_sim_limits", True))
        patch_code = _build_patch_code(effort_over, velocity_over, train_script, _repo_root(), patch_sim_limits)
        patch_script = _write_patch_script(patch_code)
        script_index = cmd.index(script_path)
        cmd_prefix = cmd[:script_index]
        cmd = cmd_prefix + [_to_cmd_path(patch_script)] + cmd[script_index + 1 :]
    else:
        raise ValueError("base.override_mode must be 'patched_register'.")
    return cmd


def _resolved_python_for_env(cmd: List[str]) -> str | None:
    if not cmd:
        return None
    first = Path(cmd[0])
    if first.name.lower() in {"python.bat", "python.sh"}:
        return str(first)
    return None


def _run_command_with_log(cmd: List[str], env: dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        log_file.write("Command: " + " ".join(cmd) + "\n\n")
        log_file.flush()
        process = subprocess.Popen(
            cmd,
            cwd=_repo_root(),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        return process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sweep K1 Knee_Pitch limits and/or run a sequence of tasks for IsaacLab-K1-Locomotion."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).with_name("task_runner_config.yaml")),
        help="Path to task_runner_config.yaml",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    parser.add_argument("--start-index", type=int, default=0, help="Minimum target sweep index (0-based, regardless of execution order).")
    parser.add_argument(
        "--execution-order",
        choices=("ascending", "descending"),
        default=None,
        help="Limit combination order; descending runs larger effort, then larger velocity first. Task order and indexes stay unchanged.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of runs to execute.")
    parser.add_argument("--num-envs", type=int, default=None, help="Override num_envs for this run.")
    parser.add_argument("--max-iterations", type=int, default=None, help="Override max_iterations for this run.")
    parser.add_argument(
        "--index-ranges",
        type=str,
        default=None,
        help="Index ranges override (examples: 0-10 or 0-10,20-30).",
    )
    parser.add_argument(
        "--ignore-completed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Ignore completed_indexes and rerun target indexes.",
    )
    parser.add_argument(
        "--completed-indexes-file",
        type=str,
        default=None,
        help="Path override for completed indexes JSON file.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Checkpoint .pt path to resume the matching sweep run from.",
    )
    parser.add_argument(
        "--resume-run",
        type=str,
        default=None,
        help="Task-runner state dir/json or train run dir containing model_*.pt to resume from.",
    )
    parser.add_argument(
        "--state",
        type=str,
        default=None,
        help="Existing task_runner_state.json to continue, or output state path for a new sweep.",
    )
    parser.add_argument(
        "--skip-completed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip runs marked completed in task_runner state.",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = _load_yaml(cfg_path)
    base = cfg.get("base") or {}
    config_index_ranges = base.get("index_ranges")
    config_ignore_completed = bool(base.get("ignore_completed", False))
    config_completed_indexes_file = base.get("completed_indexes_file")
    if args.num_envs is not None:
        base["num_envs"] = args.num_envs
    if args.max_iterations is not None:
        base["_cli_extra_args"] = ["--max_iterations", str(args.max_iterations)]
    if args.index_ranges is not None:
        base["index_ranges"] = args.index_ranges
    if args.ignore_completed is not None:
        base["ignore_completed"] = bool(args.ignore_completed)
    if args.completed_indexes_file is not None:
        base["completed_indexes_file"] = args.completed_indexes_file
    if args.execution_order is not None:
        base["execution_order"] = args.execution_order
    sweep = cfg.get("sweep") or {}

    task_specs = _build_task_specs(base, sweep)
    multi_task = bool(sweep.get("tasks"))
    chain_resume = bool(sweep.get("chain_resume", False))

    joint_keys = sweep.get("joint_keys")
    if joint_keys is None:
        joint_keys = [".*_Knee_Pitch"]
    if not isinstance(joint_keys, list) or not joint_keys:
        raise RuntimeError("sweep.joint_keys must be a non-empty list.")

    # effort_limit / velocity_limit may be omitted (or null) to keep the env's own limits.
    effort_cfg = sweep.get("effort_limit")
    velocity_cfg = sweep.get("velocity_limit")
    default_effort: dict[str, float] = {}
    default_velocity: dict[str, float] = {}
    effort_dict: dict[str, float] = {}
    velocity_dict: dict[str, float] = {}
    if effort_cfg is not None or velocity_cfg is not None or any(
        spec.checkpoint_search and spec.checkpoint_search.get("match_limits", True) for spec in task_specs
    ):
        default_effort, default_velocity, effort_dict, velocity_dict = _load_limit_dicts(joint_keys)
    effort_axis = (
        _build_effort_axis(effort_cfg, max(default_effort.values())) if effort_cfg is not None else SweepAxis([None])
    )
    velocity_axis = (
        _build_axis(velocity_cfg, max(default_velocity.values())) if velocity_cfg is not None else SweepAxis([None])
    )

    train_script = _repo_root() / Path(base.get("train_script", "scripts/rsl_rl/train.py"))
    if not train_script.exists():
        raise RuntimeError(f"Train script not found: {train_script}")

    sweep_entries = _build_sweep_entries(base, task_specs, effort_axis, velocity_axis, multi_task)
    execution_order = base.get("execution_order", "ascending")
    execution_entries = _execution_entries(sweep_entries, execution_order)
    skip_completed = bool(base.get("skip_completed", True)) if args.skip_completed is None else bool(args.skip_completed)
    ignore_completed = bool(base.get("ignore_completed", False))
    all_indexes = [entry.index for entry in execution_entries]
    max_index = max(all_indexes) if all_indexes else -1
    target_indexes = _parse_index_ranges(base.get("index_ranges"), max_index) if max_index >= 0 else set()

    explicit_resume: dict[str, str] | None = None
    explicit_resume_index: int | None = None
    resume_state_path: Path | None = None
    if args.resume_checkpoint and args.resume_run:
        raise RuntimeError("Use only one of --resume-checkpoint or --resume-run.")
    if args.resume_checkpoint:
        checkpoint_path = _resolve_resume_run_path(args.resume_checkpoint)
        explicit_resume = _infer_resume_spec_from_checkpoint(base, checkpoint_path)
        explicit_resume_index = _infer_index_from_run_name(
            Path(explicit_resume["source_run_dir"]).name, base, sweep_entries
        )
    elif args.resume_run:
        resume_path = _resolve_resume_run_path(args.resume_run)
        resume_state_path = _state_path_from_resume_run(resume_path)
        if resume_state_path is None:
            checkpoint_path = _resume_checkpoint_from_run(resume_path)
            if checkpoint_path is None:
                raise RuntimeError(f"No task_runner_state.json or model_*.pt found in: {resume_path}")
            explicit_resume = _infer_resume_spec_from_checkpoint(base, checkpoint_path)
            explicit_resume_index = _infer_index_from_run_name(
                Path(explicit_resume["source_run_dir"]).name, base, sweep_entries
            )

    if args.state:
        state_path_arg = _resolve_resume_run_path(args.state)
        if state_path_arg.exists() and state_path_arg.is_dir():
            resume_state_path = state_path_arg / "task_runner_state.json"
        elif state_path_arg.suffix.lower() != ".json":
            resume_state_path = state_path_arg / "task_runner_state.json"
        else:
            resume_state_path = state_path_arg

    print(f"Config: {cfg_path}")
    print(f"Default joint limits: effort_limit={default_effort}, velocity_limit={default_velocity}")
    print(f"Tasks ({len(task_specs)}): {[(spec.name, spec.task) for spec in task_specs]}")
    print(f"Chain resume: {chain_resume}")
    print(f"Execution order: {execution_order}")
    print(f"Sweep counts: effort={len(effort_axis.values)}, velocity={len(velocity_axis.values)}")
    print(f"Effort values: {effort_axis.values}")
    print(f"Velocity values: {velocity_axis.values}")
    print(
        "Parameter grid in execution order (index, task, effort, velocity): "
        f"{[(e.index, e.task_spec.name, e.effort, e.velocity) for e in execution_entries]}"
    )
    if resume_state_path is not None and resume_state_path.exists():
        state = _load_state(resume_state_path)
        runner_log_root = Path(state["task_runner_log_root"])
        state_path = resume_state_path
        print(f"Loaded task runner state: {state_path}")
    else:
        timestamp = _datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        runner_log_root = _repo_root() / str(base.get("task_runner_log_dir", "logs/task_runner")) / timestamp
        state_path = (
            resume_state_path
            if resume_state_path is not None and resume_state_path.name.endswith(".json")
            else runner_log_root / "task_runner_state.json"
        )
        state = _state_template(cfg_path, base, sweep_entries, runner_log_root)

    completed_indexes_path = _completed_indexes_path(base)
    completed_indexes = _load_completed_indexes(completed_indexes_path)
    completed_from_state = {
        int(run["index"]) for run in state.get("runs", []) if str(run.get("status", "")).lower() == "completed"
    }
    completed_indexes.update(completed_from_state)

    effective_start_index = args.start_index
    if explicit_resume_index is not None:
        completed_indexes.discard(explicit_resume_index)

    target_indexes = {idx for idx in target_indexes if idx >= effective_start_index}
    if explicit_resume_index is not None:
        resume_position = all_indexes.index(explicit_resume_index)
        target_indexes.intersection_update(all_indexes[resume_position:])
        target_indexes.add(explicit_resume_index)
    if ignore_completed:
        remaining_indexes = set(target_indexes)
    else:
        remaining_indexes = set(target_indexes - completed_indexes)
    if explicit_resume_index is not None and explicit_resume_index in target_indexes:
        remaining_indexes.add(explicit_resume_index)
    if skip_completed:
        for idx in target_indexes:
            if idx in completed_indexes and idx != explicit_resume_index:
                run = _state_run(state, idx)
                run["status"] = "completed"
    print(f"Task runner logs: {runner_log_root}")
    print(f"Task runner state: {state_path}")
    print(f"Effective start index: {effective_start_index}")
    print(f"Completed indexes file: {completed_indexes_path}")
    print(f"Config completed_indexes_file: {config_completed_indexes_file}")
    print(f"CLI completed_indexes_file: {args.completed_indexes_file}")
    print(f"Effective completed_indexes_file: {base.get('completed_indexes_file')}")
    print(f"Config index_ranges: {config_index_ranges}")
    print(f"CLI index_ranges: {args.index_ranges}")
    print(f"Effective index_ranges: {base.get('index_ranges')}")
    print(f"Config ignore_completed: {config_ignore_completed}")
    print(f"CLI ignore_completed: {args.ignore_completed}")
    print(f"Effective ignore_completed: {ignore_completed}")
    resume_enabled = bool(explicit_resume is not None or base.get("resume", False))
    resume_source = explicit_resume["checkpoint_path"] if explicit_resume is not None else (
        str(base.get("checkpoint")) if base.get("resume") and base.get("checkpoint") else None
    )
    print(f"Resume enabled: {resume_enabled}")
    print(f"Resume source: {resume_source}")
    print(f"Patch mode: ConfigStore-before patch, patch_sim_limits={bool(base.get('patch_sim_limits', True))}")
    print(f"Skip completed: {skip_completed}")
    print(f"Ignore completed: {ignore_completed}")
    print(f"Target indexes: {_ordered_from_set(target_indexes, all_indexes)}")
    print(f"Completed: {_ordered_from_set(completed_indexes, all_indexes)}")
    print(f"Remaining: {_ordered_from_set(remaining_indexes, all_indexes)}")
    if explicit_resume is not None:
        if explicit_resume_index is None:
            for candidate in execution_entries:
                candidate_index = candidate.index
                if candidate_index < args.start_index:
                    continue
                candidate_state = _state_run(state, candidate_index)
                if skip_completed and candidate_state.get("status") == "completed":
                    continue
                explicit_resume_index = candidate_index
                break
        print(
            "Resume checkpoint: "
            f"{explicit_resume['checkpoint_path']} "
            f"(load_run={explicit_resume['load_run']}, checkpoint={explicit_resume['checkpoint']})"
        )
        if explicit_resume_index is None:
            print("[WARN] Could not infer or select a sweep index for the checkpoint.")
        else:
            print(f"Resume checkpoint matched sweep index: {explicit_resume_index}")

    executed = 0
    if not args.dry_run:
        _save_completed_indexes(completed_indexes_path, completed_indexes)
        _save_state(state, state_path)

    dry_run_planned: set[int] = set()
    for entry in execution_entries:
        index, effort, velocity, run_name = entry.index, entry.effort, entry.velocity, entry.run_name
        if index not in target_indexes:
            continue
        if args.limit is not None and executed >= args.limit:
            break

        state_run = _state_run(state, index)
        if index not in remaining_indexes:
            print(f"\n[{index}] skipping (not remaining) run_name={run_name}")
            continue
        if skip_completed and not ignore_completed and state_run.get("status") == "completed" and index != explicit_resume_index:
            print(f"\n[{index}] skipping completed run_name={run_name}")
            continue

        spec = entry.task_spec
        chained_in_dry_run = (
            args.dry_run
            and chain_resume
            and entry.task_pos > 0
            and not spec.checkpoint
            and not spec.checkpoint_search
            and (index - 1) in dry_run_planned
            and not (explicit_resume is not None and explicit_resume_index in (None, index))
        )
        if chained_in_dry_run:
            # In a dry run the previous stage has not produced a checkpoint yet; show the planned chain.
            placeholder = f"<latest checkpoint of [{index - 1}] {sweep_entries[index - 1].run_name}>"
            resume_spec, blocked_reason = {"checkpoint_path": placeholder, "checkpoint": placeholder}, None
        else:
            resume_spec, blocked_reason = _resume_spec_for_index(
                state,
                index,
                base,
                explicit_resume,
                explicit_resume_index,
                sweep_entries,
                chain_resume,
                joint_keys,
                (default_effort, default_velocity),
            )
        if blocked_reason is not None:
            print(f"\n[{index}] blocked run_name={run_name}: {blocked_reason}")
            if not args.dry_run:
                state_run["status"] = "blocked"
                state_run["last_error"] = blocked_reason
                _save_state(state, state_path)
            continue
        cmd = _build_command(
            base,
            train_script,
            effort,
            velocity,
            joint_keys,
            effort_dict,
            velocity_dict,
            resume_spec=resume_spec,
            entry=entry,
        )
        attempts = int(state_run.get("attempts") or 0) + 1
        suffix = "" if attempts == 1 else f"_attempt{attempts}"
        task_prefix = f"{entry.task_spec.name}_" if multi_task else ""
        log_path = (
            runner_log_root
            / f"{index:04d}_{task_prefix}eff{_format_value(effort)}_vel{_format_value(velocity)}{suffix}.log"
        )
        print(f"\n[{index}] task={entry.task_spec.task} ({entry.task_spec.name}), effort_limit={effort}, velocity_limit={velocity}")
        print(f"Run name: {run_name}")
        if resume_spec is not None:
            print(
                "Resume: "
                f"load_run={resume_spec.get('load_run')}, "
                f"checkpoint={resume_spec['checkpoint']}, "
                f"path={resume_spec['checkpoint_path']}"
            )
        else:
            print("Resume: none (train from scratch)")
        print("Command:", " ".join(cmd))
        print(f"Log: {log_path}")

        executed += 1
        if args.dry_run:
            dry_run_planned.add(index)
            continue

        state_run["status"] = "running"
        state_run["attempts"] = attempts
        state_run["last_log"] = str(log_path)
        state_run["resume_from"] = resume_spec["checkpoint_path"] if resume_spec is not None else None
        state_run["last_command"] = cmd
        _save_state(state, state_path)

        env = os.environ.copy()
        env.pop("CONDA_PREFIX", None)
        if not env.get("ISAACSIM_PYTHON"):
            resolved_python = _resolved_python_for_env(cmd)
            if resolved_python:
                env["ISAACSIM_PYTHON"] = resolved_python
                print(f"ISAACSIM_PYTHON auto-set for child: {resolved_python}")
        return_code = _run_command_with_log(cmd, env, log_path)
        state_run["last_return_code"] = return_code
        latest_train_run = _find_latest_train_run_dir(base, run_name)
        if latest_train_run is not None:
            state_run["train_log_dir"] = str(latest_train_run)
            latest_checkpoint = _latest_checkpoint(latest_train_run)
            state_run["latest_checkpoint"] = str(latest_checkpoint) if latest_checkpoint else None
        if return_code != 0:
            state_run["status"] = "failed"
            _save_state(state, state_path)
            print(f"Run failed (index={index}, code={return_code}). Continuing.")
            continue
        state_run["status"] = "completed"
        completed_indexes.add(index)
        remaining_indexes.discard(index)
        _save_completed_indexes(completed_indexes_path, completed_indexes)
        _save_state(state, state_path)

    print("\nSweep finished.")
    if args.dry_run:
        print(f"Task runner state planned (dry-run, not written): {state_path}")
    else:
        print(f"Task runner state saved: {state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
