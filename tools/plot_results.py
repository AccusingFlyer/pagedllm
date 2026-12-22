"""Draws the README charts from benchmark result files. Every point is read from
a file; nothing is typed in here.

  python tools/plot_results.py throughput OUT.png http_*.json
  python tools/plot_results.py matmul OUT.png FIRST_kernels.json LAST_kernels.json bandwidth.json
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
# Fixed color per entity, whichever files are given.
SERVERS = {"pagedllm": "#257de0", "vllm": "#f47230", "llama.cpp": "#00b894"}
SERVER_NAMES = {"pagedllm": "pagedllm", "vllm": "vLLM", "llama.cpp": "llama.cpp"}
plt.rcParams.update({"font.size": 11, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "svg.fonttype": "path"})


def load(path):
    with open(path) as f:
        return json.load(f)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def line(ax, x, y, color, label):
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
            solid_capstyle="round", label=label)


def throughput(out, paths):
    results = [load(p) for p in paths]
    groups = [("FP16", [r for r in results if r["precision"] == "fp16"]),
              ("INT4", [r for r in results if r["precision"] != "fp16"])]
    groups = [g for g in groups if g[1]]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.2), squeeze=False, sharey=True, facecolor=SURFACE)
    for ax, (title, rows) in zip(axes[0], groups):
        style(ax)
        for r in rows:
            key = next(k for k in SERVERS if r["server"].startswith(k))
            x = [p["concurrency"] for p in r["results"]]
            y = [p["output_tokens_per_s"]["median"] for p in r["results"]]
            low = [p["output_tokens_per_s"]["min"] for p in r["results"]]
            high = [p["output_tokens_per_s"]["max"] for p in r["results"]]
            ax.vlines(x, low, high, color=SERVERS[key], linewidth=1.5)
            line(ax, x, y, SERVERS[key], SERVER_NAMES[key])
            ax.annotate(f"{y[-1]:,.0f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center")
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(c) for c in x])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.margins(x=0.12)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Concurrent requests")
        ax.legend(frameon=False, loc="upper left")
    axes[0][0].set_ylabel("Output tokens per second")
    r = results[0]
    fig.suptitle(f"{r['model']} on one Tesla T4, {r['prompt_tokens']} prompt and {r['output_tokens']} output tokens, "
                 f"median of {r['runs']} runs", x=0.01, ha="left", fontsize=11, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=170)


def matmul(out, paths):
    """Speed of the largest FP16 matmul against the memory limit, before and after."""
    first, last, bandwidth = map(load, paths)
    limit = bandwidth["results"]["device_read"]["median"]

    def best(result, matches):
        speed = {}
        for r in result["results"]:
            if r["shape"] == "8960x1536" and matches(r["kernel"]):
                speed[r["rows"]] = max(speed.get(r["rows"], 0), r["gflops"])
        return sorted(speed), [speed[n] for n in sorted(speed)]

    series = [
        ("Tensor cores, final version", "#257de0", best(last, lambda k: k.startswith("fp16_tensor_core"))),
        ("Tensor cores, first version", "#f47230", best(first, lambda k: k == "fp16_tensor_core")),
        ("Regular cores", "#00b894", best(first, lambda k: k == "fp16")),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.8), facecolor=SURFACE)
    style(ax)
    for label, color, (x, y) in series:
        line(ax, x, y, color, label)
        ax.annotate(f"{y[-1]:,.0f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center")
    # FP16 weights are 2 bytes and take 2 operations per row, so the memory limit
    # in GFLOP/s is simply the bandwidth times the number of rows.
    top = max(max(y) for _, _, (_, y) in series)
    ends = [1, 1.6 * top / limit]
    ax.plot(ends, [limit * e for e in ends], color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1)
    ax.annotate(f"memory limit, {limit:.0f} GB/s", (6, limit * 6), xytext=(-8, 8), textcoords="offset points", ha="right", color=MUTED)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ticks = [n for n in series[2][2][0]]
    ax.set_xticks(ticks, [str(n) for n in ticks])
    ax.minorticks_off()
    ax.margins(x=0.1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel("Rows multiplied at once")
    ax.set_ylabel("GFLOP/s")
    ax.set_title(f"FP16 matmul on {last['gpu']}, 8960x1536 weights", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=170)


{"throughput": throughput, "matmul": matmul}[sys.argv[1]](sys.argv[2], sys.argv[3:])
