"""llama.cpp's RPC backend on the emulator's nodes (experiments.llama.baseline), from the newest runs under
runs/baseline/."""

import json
from typing import Any

import matplotlib.pyplot as plt

from common import ROOT
from common.record import git_version
from experiments.figures.style import INK, INK2, S, footer, save

BASELINE = ROOT / "runs" / "baseline"


def baseline_run(prefix: str) -> dict[str, Any] | None:
    """Newest runs/baseline/<prefix>-<time>/ measured with the full test (128-token prompt)."""
    for d in sorted(BASELINE.glob(f"{prefix}-2*"), reverse=True):
        try:
            s = json.loads((d / "summary.json").read_text())
        except OSError, ValueError:
            continue
        r = {x["kind"]: x for x in s.get("results", [])}
        if r.get("prefill", {}).get("tokens") == 128:
            r["_run"], r["_summary"] = d.name, s
            return r
    return None


def fig_llama_rpc() -> None:
    ref = baseline_run("single-pi")
    series = [("layer", "rpc{}-layer"), ("layer, no delay", "rpc{}-layer-nodelay"), ("tensor", "rpc{}-tensor")]
    nodes = (8, 15)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    width = 0.26
    for ax, kind in zip(axes, ("decode", "prefill"), strict=False):
        for k, (name, pat) in enumerate(series):
            for j, n in enumerate(nodes):
                r = baseline_run(pat.format(n))
                if not r:
                    continue
                v = r[kind]["emulated_tok_s"]
                x = j + (k - 1) * width
                ax.bar(x, v, width * 0.9, color=S[k], label=name if j == 0 else None)
                ax.text(x, v, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        if ref:
            v = ref[kind]["emulated_tok_s"]
            ax.axhline(v, color=INK2, lw=1)
            ax.text(1.45, v, "1 Pi", fontsize=9, color=INK2, va="bottom", ha="right")
        ax.set_xticks(range(len(nodes)), [f"{n} nodes" for n in nodes])
        ax.set_xlim(-0.5, 1.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("tok/s (emulated)")
        ax.set_title(kind)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=9, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("llama.cpp RPC, Qwen4-35B-A3B Q4_K_M", x=0.06, ha="left", fontsize=12)
    fig.tight_layout()
    runs = [r for r in (baseline_run(p.format(n)) for _, p in series for n in nodes) if r] + ([ref] if ref else [])
    stamps = sorted(r["_run"].rsplit("-", 2)[-2] + "-" + r["_run"].rsplit("-", 1)[-1] for r in runs)
    llama = next((r["_summary"]["llama.cpp"] for r in runs if r["_summary"].get("llama.cpp")), None) or git_version(
        ROOT / "third_party" / "llama.cpp", dirty=False
    )
    gits = sorted({r["_summary"]["git"] for r in runs if r["_summary"].get("git")})
    footer(
        fig,
        f"llama.cpp {llama} · runs/baseline/*-{stamps[0]} … {stamps[-1]}"
        + (f" · commit{'s' if len(gits) > 1 else ''} {', '.join(gits)}" if gits else ""),
    )
    save(fig, "llama_rpc")
