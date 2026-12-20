"""OSMO workflow YAML exporter and submission helpers for Human2Sim E2E."""

from __future__ import annotations

import heapq
import json
import math
import os
import re
import shlex
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import E2EConfig
from .runner import Stage, StageError

DEFAULT_RESOURCES: dict[str, Any] = {
    "cpu": 8,
    "gpu": 0,
    "memory": "16Gi",
    "storage": "50Gi",
}

_YAML_PLAIN_RESERVED = frozenset(
    {
        "true",
        "false",
        "yes",
        "no",
        "on",
        "off",
        "null",
        "~",
        ".inf",
        "-.inf",
        "+.inf",
        ".nan",
    }
)
_YAML_NUMBER_RE = re.compile(
    r"^[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?$"
    r"|^0x[0-9a-fA-F]+$"
    r"|^0o[0-7]+$"
)
_YAML_UNSAFE_START = frozenset("-?:,[]{}#&*!|>'\"%@`")


def _yaml_scalar(value: Any) -> str:
    """Serialize a Python scalar into a deterministic YAML 1.2 scalar."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return ".nan"
        if math.isinf(value):
            return ".inf" if value > 0 else "-.inf"
        return str(value)
    if value is None:
        return "null"

    text = str(value)
    if text == "???":
        return "???"
    if (
        text
        and text == text.strip()
        and text[0] not in _YAML_UNSAFE_START
        and not text.endswith(":")
        and all(ord(ch) >= 0x20 and ch != "\x7f" for ch in text)
        and not any(
            token in text
            for token in (": ", " #", "{", "}", "[", "]", ",", '"', "'")
        )
        and text.lower() not in _YAML_PLAIN_RESERVED
        and not _YAML_NUMBER_RE.match(text)
    ):
        return text
    return json.dumps(text, ensure_ascii=False)


def sanitize_task_name(name: str) -> str:
    """Convert a Stage.name into a valid lowercase OSMO task identifier."""
    lowered = name.lower()
    replaced = re.sub(r"[^a-z0-9_-]", "_", lowered)
    collapsed = re.sub(r"_+", "_", replaced)
    cleaned = collapsed.strip("_")
    if not cleaned or not re.fullmatch(r"[a-z0-9_-]+", cleaned):
        raise StageError(
            f"stage name {name!r} cannot be sanitized into a valid OSMO task identifier"
        )
    return cleaned


def validate_stage_dag(stages: Sequence[Stage]) -> list[Stage]:
    """Validate stage uniqueness/acyclicity and return deterministic topological order.

    External dependencies in ``stage.needs`` that are not present in ``stages``
    are tolerated so subsets of a workflow can be exported cleanly.
    """
    stage_by_name: dict[str, Stage] = {}
    order_index: dict[str, int] = {}
    for idx, stage in enumerate(stages):
        if stage.name in stage_by_name:
            raise StageError(f"duplicate stage name in DAG: {stage.name!r}")
        stage_by_name[stage.name] = stage
        order_index[stage.name] = idx

    dependents: dict[str, list[str]] = {stage.name: [] for stage in stages}
    in_degree: dict[str, int] = {}
    for stage in stages:
        internal_deps = {dep for dep in stage.needs if dep in stage_by_name}
        in_degree[stage.name] = len(internal_deps)
        for dep in internal_deps:
            dependents[dep].append(stage.name)

    ready_heap: list[tuple[int, str]] = [
        (order_index[stage.name], stage.name)
        for stage in stages
        if in_degree[stage.name] == 0
    ]
    heapq.heapify(ready_heap)

    ordered: list[Stage] = []
    while ready_heap:
        _, current = heapq.heappop(ready_heap)
        ordered.append(stage_by_name[current])
        for child in dependents[current]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                heapq.heappush(ready_heap, (order_index[child], child))

    if len(ordered) != len(stages):
        cyclic = sorted(
            name for name, degree in in_degree.items() if degree > 0
        )
        raise StageError(
            f"cycle detected in stage dependencies: {', '.join(cyclic)}"
        )
    return ordered


def _normalize_resources(raw: Mapping[str, Any]) -> dict[str, Any]:
    cpu_raw = raw.get("cpu")
    gpu_raw = raw.get("gpu")
    memory_raw = raw.get("memory")
    storage_raw = raw.get("storage")

    cpu = int(cpu_raw) if cpu_raw is not None else int(DEFAULT_RESOURCES["cpu"])
    gpu = int(gpu_raw) if gpu_raw is not None else int(DEFAULT_RESOURCES["gpu"])
    memory = (
        str(memory_raw)
        if memory_raw is not None
        else str(DEFAULT_RESOURCES["memory"])
    )
    storage = (
        str(storage_raw)
        if storage_raw is not None
        else str(DEFAULT_RESOURCES["storage"])
    )
    if cpu <= 0:
        raise StageError(f"invalid cpu resource value: {cpu!r}")
    if gpu < 0:
        raise StageError(f"invalid gpu resource value: {gpu!r}")
    return {
        "cpu": cpu,
        "gpu": gpu,
        "memory": memory,
        "storage": storage,
    }


def _resource_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "custom"


def _resource_profile_name(
    spec: Mapping[str, Any],
    existing_names: set[str],
) -> str:
    if (
        spec["cpu"] == DEFAULT_RESOURCES["cpu"]
        and spec["gpu"] == DEFAULT_RESOURCES["gpu"]
        and spec["memory"] == DEFAULT_RESOURCES["memory"]
        and spec["storage"] == DEFAULT_RESOURCES["storage"]
    ):
        base = "cpu_default"
    elif spec["gpu"] > 0:
        base = f"gpu_{spec['gpu']}_{_resource_slug(str(spec['memory']))}"
    else:
        base = f"cpu_{spec['cpu']}_{_resource_slug(str(spec['memory']))}"

    if base not in existing_names:
        return base
    detailed = f"{base}_{spec['cpu']}c_{_resource_slug(str(spec['storage']))}"
    if detailed not in existing_names:
        return detailed
    suffix = 2
    while f"{detailed}_{suffix}" in existing_names:
        suffix += 1
    return f"{detailed}_{suffix}"


def _resolve_image(
    config: E2EConfig,
    stage: Stage,
    *,
    image_registry: str,
    default_image: str,
) -> str:
    if stage.image and stage.image.strip():
        image = stage.image.strip()
    elif default_image and default_image.strip():
        image = default_image.strip()
    else:
        image = f"robotic-grounding:{config.runtime['image_version']}"

    prefix = image_registry.strip().rstrip("/")
    if prefix and "/" not in image:
        image = f"{prefix}/{image}"
    return image


def _comment_line(label: str, value: str) -> str:
    sanitized = " ".join(value.splitlines()).strip()
    return f"# {label}: {sanitized}"


def _render_entry_script(stage: Stage) -> str:
    lines: list[str] = [
        "set -euo pipefail",
        _comment_line("Stage", stage.name),
        _comment_line("Description", stage.description or "stage"),
        _comment_line("Runtime profile", stage.runtime_profile or "default"),
    ]
    if not stage.commands:
        escaped_name = (
            stage.name.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("$", "\\$")
            .replace("`", "\\`")
        )
        lines.append(f'echo "No commands for stage {escaped_name}"')
        return "\n".join(lines)

    total = len(stage.commands)
    for index, command in enumerate(stage.commands, start=1):
        lines.append("")
        lines.append(_comment_line(f"Command {index}/{total}", command.label))
        lines.append("(")
        for key in sorted(command.unset_env):
            lines.append(f"  unset {shlex.quote(key)}")
        for key, val in sorted(command.env.items()):
            lines.append(f"  export {key}={shlex.quote(str(val))}")
        lines.append(f"  cd {shlex.quote(str(command.cwd))}")
        lines.append(f"  {shlex.join(command.argv)}")
        lines.append(")")
    return "\n".join(lines)


def export_osmo_workflow(
    config: E2EConfig,
    stages: Sequence[Stage],
    *,
    workflow_name: str | None = None,
    image_registry: str = "",
    default_image: str = "",
    output_base_url: str = "{{swift_output_base}}",
    include_live: bool = False,
) -> str:
    """Compile E2E stages into a deterministic OSMO workflow YAML string."""
    exportable = [
        stage for stage in stages if include_live or stage.cache_policy != "live"
    ]
    if not exportable:
        raise StageError("no exportable stages remain for OSMO workflow export")

    ordered = validate_stage_dag(exportable)

    task_names: dict[str, str] = {}
    owner_by_task_name: dict[str, str] = {}
    for stage in ordered:
        task_name = sanitize_task_name(stage.name)
        previous = owner_by_task_name.get(task_name)
        if previous is not None:
            raise StageError(
                f"OSMO task name collision: stages {previous!r} and {stage.name!r} "
                f"both sanitize to {task_name!r}"
            )
        owner_by_task_name[task_name] = stage.name
        task_names[stage.name] = task_name

    resolved_workflow_name = (
        workflow_name.strip()
        if workflow_name is not None and workflow_name.strip()
        else f"human2sim_{config.workflow['sequence_id']}"
    )
    resolved_output_base = output_base_url.strip().rstrip("/")
    if not resolved_output_base:
        raise StageError("output_base_url cannot be empty")

    resource_profiles: dict[str, dict[str, Any]] = {}
    profile_by_spec: dict[tuple[int, int, str, str], str] = {}
    stage_resource_profile: dict[str, str] = {}
    for stage in ordered:
        spec = _normalize_resources(stage.resources)
        spec_key = (
            int(spec["cpu"]),
            int(spec["gpu"]),
            str(spec["memory"]),
            str(spec["storage"]),
        )
        profile_name = profile_by_spec.get(spec_key)
        if profile_name is None:
            profile_name = _resource_profile_name(spec, set(resource_profiles))
            profile_by_spec[spec_key] = profile_name
            resource_profiles[profile_name] = spec
        stage_resource_profile[stage.name] = profile_name

    lines: list[str] = [
        "# Generated by Human2Sim E2E OSMO exporter",
        "workflow:",
        f"  name: {_yaml_scalar('{{workflow_name}}')}",
        "  resources:",
    ]
    for profile_name, spec in resource_profiles.items():
        lines.append(f"    {profile_name}:")
        lines.append(f"      cpu: {_yaml_scalar(spec['cpu'])}")
        lines.append(f"      gpu: {_yaml_scalar(spec['gpu'])}")
        lines.append(f"      memory: {_yaml_scalar(spec['memory'])}")
        lines.append(f"      storage: {_yaml_scalar(spec['storage'])}")

    lines.append("")
    lines.append("  tasks:")
    for stage in ordered:
        task_name = task_names[stage.name]
        image = _resolve_image(
            config,
            stage,
            image_registry=image_registry,
            default_image=default_image,
        )
        resource_name = stage_resource_profile[stage.name]

        upstream_tasks: list[str] = []
        seen_upstream: set[str] = set()
        for dep in stage.needs:
            dep_task = task_names.get(dep)
            if dep_task is not None and dep_task not in seen_upstream:
                seen_upstream.add(dep_task)
                upstream_tasks.append(dep_task)

        lines.append(f"  - name: {_yaml_scalar(task_name)}")
        lines.append(f"    image: {_yaml_scalar(image)}")
        lines.append(f"    resource: {_yaml_scalar(resource_name)}")
        lines.append("    command: [/bin/bash]")
        lines.append("    args: [/tmp/entry.sh]")
        if upstream_tasks:
            lines.append("    inputs:")
            for dep_task in upstream_tasks:
                lines.append(f"    - task: {_yaml_scalar(dep_task)}")
        lines.append("    outputs:")
        lines.append(
            f"    - url: {_yaml_scalar(f'{resolved_output_base}/{task_name}/')}"
        )
        lines.append("    files:")
        lines.append("    - path: /tmp/entry.sh")
        lines.append("      contents: |-")
        script = _render_entry_script(stage)
        for script_line in script.splitlines():
            if script_line:
                lines.append(f"        {script_line}")
            else:
                lines.append("")
        lines.append("")

    workflow_body = "\n".join(lines)
    default_lines: list[str] = [
        "default-values:",
        f"  workflow_name: {_yaml_scalar(resolved_workflow_name)}",
        f"  image_tag: {_yaml_scalar(str(config.runtime['image_version']))}",
    ]
    if "{{swift_output_base}}" in workflow_body:
        default_lines.append("  swift_output_base: ???")

    return workflow_body + "\n" + "\n".join(default_lines) + "\n"


def write_osmo_workflow(path: Path, content: str) -> Path:
    """Write a rendered OSMO workflow YAML file atomically."""
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{resolved.name}.", dir=resolved.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, resolved)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return resolved


def build_osmo_submit_command(
    workflow_yaml: Path,
    *,
    pool: str | None = None,
    set_values: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Build the ``osmo workflow submit`` CLI invocation."""
    cmd: list[str] = ["osmo", "workflow", "submit", str(workflow_yaml)]
    if pool is not None and pool.strip():
        cmd.extend(("--pool", pool.strip()))
    if set_values:
        for key, value in sorted(set_values.items()):
            cmd.extend(("--set", f"{key}={value}"))
    return tuple(cmd)


def submit_osmo_workflow(
    workflow_yaml: Path,
    *,
    pool: str | None = None,
    set_values: Mapping[str, str] | None = None,
    dry_run: bool = False,
) -> tuple[str, ...]:
    """Submit a rendered OSMO workflow YAML or print the dry-run command."""
    cmd = build_osmo_submit_command(
        workflow_yaml, pool=pool, set_values=set_values
    )
    if dry_run:
        print(f"[DRY-RUN] {shlex.join(cmd)}")
        return cmd
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise StageError(
            "osmo CLI not found on PATH; install the OSMO client before submitting"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise StageError(
            f"osmo workflow submit failed with exit code {exc.returncode}"
        ) from exc
    return cmd
