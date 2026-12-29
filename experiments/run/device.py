"""The device a run's nodes stand for, as the lines of a plan (common.device; device/device_lines.h)."""

import re
from pathlib import Path

from common import ROOT
from common.device import device_lines
from experiments import model_tag


def message_instructions(model: Path, stages: int, shards_per_stage: int) -> int:
    """work_message of simulator/profiles/<the model's family>-<stages>x<shards a stage>.txt; 0 without such a
    profile"""
    family = model_tag(model).partition("-")[0].lower()
    profile = ROOT / "simulator" / "profiles" / f"{family}-{stages}x{shards_per_stage}.txt"
    m = re.search(r"^work_message (\d+)$", profile.read_text(), re.M) if profile.exists() else None
    return int(m[1]) if m else 0


def device_of(emulate: str, message: int, core: bool = True, host_ghz: float | None = None) -> dict[str, str]:
    """The lines of the device `emulate` names (none: the host's sockets) and the network's, by their first words; its
    CPU at the host's frequency host_ghz (None: the one its core's costs were measured at). Its core is with what a
    message stands for where its work is reckoned before it is done, in the protocol's instructions
    (message_instructions): what a simulation of the layout charges. core False: the core is not charged, and has no
    line"""
    lines = device_lines(emulate or "host", host_ghz, core=core)
    if "core" in lines:
        lines["core"] = " ".join([*lines["core"].split()[:-1], str(message)])
    return lines


def cpu_lines(device: dict[str, str]) -> list[str]:
    """of a device's lines, its CPU's and memory's: pad, cache_kib, core; none if its CPU is not emulated"""
    return [device[k] for k in ("pad", "cache_kib", "core") if k in device]


def describe_message_work(device: dict[str, str]) -> str:
    """what the plan reckons a message's work at, in the protocol's instructions"""
    if "core" not in device:
        return "its core not charged"
    n = int(device["core"].split()[-1])
    return (
        f"a message's work reckoned at {n} instructions (the layout's profile)"
        if n
        else "a message's work not reckoned (no profile of the layout)"
    )
