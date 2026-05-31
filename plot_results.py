import argparse
import json
import re
from collections import defaultdict
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHOD_ORDER = ["frozen", "small_reft", "full_ft", "reft", "l0_reft"]
METHOD_LABELS = {
    "frozen": "Frozen",
    "small_reft": "Small DiReFT",
    "full_ft": "Full FT",
    "reft": "DiReFT",
    "l0_reft": "$L_0$ DiReFT",
}
METHOD_COLORS = {
    "frozen": "tab:gray",
    "small_reft": "tab:pink",
    "full_ft": "tab:green",
    "reft": "tab:blue",
    "l0_reft": "tab:red",
}

OUT_DIR = Path("plots")

# Non-L0: {method}-s{seed}-{epochs}-{lr}-{task}.json
# L0:     {method}-s{seed}-lam{lambda}-{epochs}-{lr}-{task}.json
_METRICS_REGEX = re.compile(
    r"(?:(?P<model>gpt2-\w+)-)?(?P<method>[a-z0-9_]+)-s(?P<seed>\d+)"
    r"(?:-lam(?P<lam>[\d.]+))?"
    r"-\d+-[\d.e-]+-(?P<task>sonnet|paraphrase)\.json$"
)


def discover_metrics(
    metrics_dir="metrics",
    task_filter=None,
    method_filter=None,
    seed_filter=None,
    l0_lambdas=None,
):
    if l0_lambdas is None:
        l0_lambdas = {}
    data = defaultdict(lambda: defaultdict(dict))

    for path in sorted(glob(f"{metrics_dir}/*.json")):
        m = _METRICS_REGEX.search(path)
        if not m:
            continue
        method = m.group("method")
        seed = int(m.group("seed"))
        task = m.group("task")
        lam = m.group("lam")

        if task_filter and task not in task_filter:
            continue
        if method_filter and method not in method_filter:
            continue
        if seed_filter and seed not in seed_filter:
            continue
        if method == "l0_reft" and task in l0_lambdas:
            expected = l0_lambdas[task]
            if lam is None or float(lam) != expected:
                continue

        with open(path) as f:
            data[task][method][seed] = json.load(f)

    return data


def discover_pareto(metrics_dir="metrics", task_filter=None, seed_filter=None):
    data = defaultdict(lambda: defaultdict(dict))

    for path in sorted(glob(f"{metrics_dir}/*.json")):
        m = _METRICS_REGEX.search(path)
        if not m:
            continue
        method = m.group("method")
        if method != "l0_reft":
            continue

        seed = int(m.group("seed"))
        task = m.group("task")

        if m.group("lam"):
            lam = float(m.group("lam"))
        else:
            lam = None

        if lam is None:
            continue  # skip L0 runs without explicit lambda in filename
        if task_filter and task not in task_filter:
            continue
        if seed_filter and seed not in seed_filter:
            continue

        with open(path) as f:
            data[task][lam][seed] = json.load(f)

    return data


def _methods_present(task_data):
    return [m for m in METHOD_ORDER if m in task_data]


def _setup():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
        }
    )
    OUT_DIR.mkdir(exist_ok=True)


def _seed_aggregate(seed_dict, key):
    arrays = []
    for seed, metrics in sorted(seed_dict.items()):
        if key in metrics:
            arrays.append(np.array(metrics[key]))
    if not arrays:
        return None, None, 0

    min_len = min(len(a) for a in arrays)
    arrays = [a[:min_len] for a in arrays]
    stacked = np.stack(arrays)
    return stacked.mean(axis=0), stacked.std(axis=0), len(arrays)


def _final_metric(seed_dict, key, agg="last"):
    values = []
    for seed, metrics in sorted(seed_dict.items()):
        if key not in metrics:
            continue
        val = metrics[key]
        if isinstance(val, (int, float)):
            values.append(val)
            continue
        if len(val) == 0:
            continue
        if agg == "last":
            values.append(val[-1])
        elif agg == "max":
            values.append(max(val))
        elif agg == "min":
            values.append(min(val))
    return values


def plot_training_curves(task, task_data, metric_key, ylabel, title_suffix=""):
    methods = _methods_present(task_data)
    if not methods:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in methods:
        mean, std, n = _seed_aggregate(task_data[method], metric_key)
        if mean is None:
            continue
        epochs = np.arange(len(mean))
        label = METHOD_LABELS.get(method, method)
        if n > 1:
            label += f" (n={n})"
        color = METHOD_COLORS.get(method, None)
        ax.plot(epochs, mean, label=label, color=color, linewidth=1.8)
        if n > 1:
            ax.fill_between(epochs, mean - std, mean + std, alpha=0.15, color=color)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{task.capitalize()} - {ylabel}{title_suffix}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    fname = f"{task}_{metric_key}.png"
    plt.savefig(OUT_DIR / fname)
    plt.close()
    print(f"  {fname}")


def plot_l0_sparsity(task, task_data):
    if "l0_reft" not in task_data:
        return

    seed_dict = task_data["l0_reft"]
    sparsity_mean, sparsity_std, n = _seed_aggregate(seed_dict, "sparsity_frac")
    gate_mean, gate_std, _ = _seed_aggregate(seed_dict, "mean_gate_value")

    if sparsity_mean is None:
        return

    fig, ax1 = plt.subplots(figsize=(7, 4))
    epochs = np.arange(len(sparsity_mean))

    color1 = "tab:red"
    ax1.plot(
        epochs, sparsity_mean * 100, color=color1, linewidth=1.8, label="Sparsity %"
    )
    if n > 1:
        ax1.fill_between(
            epochs,
            (sparsity_mean - sparsity_std) * 100,
            (sparsity_mean + sparsity_std) * 100,
            alpha=0.15,
            color=color1,
        )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Sparsity %", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)

    if gate_mean is not None:
        ax2 = ax1.twinx()
        color2 = "tab:blue"
        ax2.plot(
            epochs,
            gate_mean,
            color=color2,
            linewidth=1.8,
            linestyle="--",
            label="Mean gate",
        )
        if n > 1:
            ax2.fill_between(
                epochs,
                gate_mean - gate_std,
                gate_mean + gate_std,
                alpha=0.15,
                color=color2,
            )
        ax2.set_ylabel("Mean gate value", color=color2)
        ax2.tick_params(axis="y", labelcolor=color2)
        ax2.set_ylim(-0.05, 1.05)

    ax1.set_title(f"{task.capitalize()} - $L_0$ sparsity progression")
    ax1.grid(alpha=0.3)
    fig.tight_layout()

    fname = f"{task}_l0_sparsity.png"
    plt.savefig(OUT_DIR / fname)
    plt.close()
    print(f"  {fname}")


def plot_l0_loss_decomposition(task, task_data):
    if "l0_reft" not in task_data:
        return

    seed_dict = task_data["l0_reft"]
    task_mean, task_std, n = _seed_aggregate(seed_dict, "task_loss")
    l0_mean, l0_std, _ = _seed_aggregate(seed_dict, "l0_loss")

    if task_mean is None or l0_mean is None:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = np.arange(len(task_mean))

    ax.plot(epochs, task_mean, label="Task loss", color="tab:blue", linewidth=1.8)
    ax.plot(epochs, l0_mean, label="$L_0$ penalty", color="tab:red", linewidth=1.8)
    if n > 1:
        ax.fill_between(
            epochs,
            task_mean - task_std,
            task_mean + task_std,
            alpha=0.15,
            color="tab:blue",
        )
        ax.fill_between(
            epochs, l0_mean - l0_std, l0_mean + l0_std, alpha=0.15, color="tab:red"
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{task.capitalize()} - $L_0$ loss decomposition")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    fname = f"{task}_l0_loss_decomp.png"
    plt.savefig(OUT_DIR / fname)
    plt.close()
    print(f"  {fname}")


def plot_pareto(task, pareto_data):
    if not pareto_data:
        return

    perf_key = "dev_acc" if task == "paraphrase" else "chrf"
    perf_label = "Dev accuracy" if task == "paraphrase" else "ChrF"

    lambdas, sparsities, perfs, sparsity_errs, perf_errs = [], [], [], [], []

    for lam in sorted(pareto_data.keys()):
        seed_dict = pareto_data[lam]

        sp_vals = _final_metric(seed_dict, "sparsity_frac", agg="last")
        p_vals = _final_metric(seed_dict, perf_key)

        if not sp_vals or not p_vals:
            continue

        lambdas.append(lam)
        sparsities.append(np.mean(sp_vals) * 100)
        sparsity_errs.append(np.std(sp_vals) * 100 if len(sp_vals) > 1 else 0.0)
        perfs.append(np.mean(p_vals))
        perf_errs.append(np.std(p_vals) if len(p_vals) > 1 else 0.0)

    if not lambdas:
        return

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(
        sparsities,
        perfs,
        xerr=sparsity_errs,
        yerr=perf_errs,
        fmt="o",
        color="tab:red",
        markersize=7,
        capsize=4,
        linewidth=1.2,
    )

    order = np.argsort(sparsities)
    ax.plot(
        np.array(sparsities)[order],
        np.array(perfs)[order],
        color="tab:red",
        linewidth=1,
        alpha=0.5,
        linestyle="--",
    )

    for i, lam in enumerate(lambdas):
        ax.annotate(
            f"$\\lambda$={lam}",
            (sparsities[i], perfs[i]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8,
        )

    ax.set_xlabel("Sparsity %")
    ax.set_ylabel(perf_label)
    ax.set_title(f"{task.capitalize()} - Pareto frontier (sparsity vs. performance)")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    fname = f"{task}_pareto.png"
    plt.savefig(OUT_DIR / fname)
    plt.close()
    print(f"  {fname}")


def main():
    parser = argparse.ArgumentParser(description="Plot experiment results")
    parser.add_argument(
        "--task",
        nargs="+",
        choices=["sonnet", "paraphrase"],
        help="Tasks to plot (default: all found)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_ORDER,
        help="Methods to include (default: all found)",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="Seeds to include (default: all found)"
    )
    parser.add_argument(
        "--sonnet_lambda",
        type=float,
        default=2.5,
        help="L0 lambda for sonnet comparison plots (default: 2.5)",
    )
    parser.add_argument(
        "--para_lambda",
        type=float,
        default=0.3,
        help="L0 lambda for paraphrase comparison plots (default: 0.3)",
    )
    parser.add_argument(
        "--metrics-dir",
        default="metrics",
        help="Directory containing metrics JSON files (default: metrics)",
    )
    args = parser.parse_args()

    _setup()

    task_filter = set(args.task) if args.task else None
    seed_filter = set(args.seeds) if args.seeds else None
    method_filter = set(args.methods) if args.methods else None

    l0_lambdas = {"sonnet": args.sonnet_lambda, "paraphrase": args.para_lambda}
    data = discover_metrics(
        metrics_dir=args.metrics_dir,
        task_filter=task_filter,
        method_filter=method_filter,
        seed_filter=seed_filter,
        l0_lambdas=l0_lambdas,
    )
    pareto = discover_pareto(
        metrics_dir=args.metrics_dir,
        task_filter=task_filter,
        seed_filter=seed_filter,
    )

    if not data and not pareto:
        print(f"No metrics files found. Expected *.json in {args.metrics_dir}/ directory.")
        return

    for task, task_data in sorted(data.items()):
        methods_found = _methods_present(task_data)
        seeds_found = sorted({s for m in task_data.values() for s in m})
        print(f"\n{task}: {len(methods_found)} methods, seeds {seeds_found}")

        if task == "sonnet":
            perf_key, hard_key, perf_agg = "chrf", "chrf_hard", "last"
            perf_label = "ChrF"
        else:
            perf_key, hard_key, perf_agg = "dev_acc", "dev_acc_hard", "max"
            perf_label = "Dev Acc"

        def _fmt(vals, is_chrf):
            if not vals:
                return "-"
            m = np.mean(vals)
            s = f" $\\pm${np.std(vals):.3f}" if len(vals) > 1 else ""
            return f"{m:.2f}{s}" if is_chrf else f"{m:.3f}{s}"

        is_chrf = task == "sonnet"
        has_l0 = "l0_reft" in task_data
        if has_l0:
            print(
                f"\n  {'Method':<16} {perf_label:>10}   {perf_label + ' (hard)':>15}   {'Sparsity':>10}"
            )
            print(f"  {'-' * 16} {'-' * 10}   {'-' * 15}   {'-' * 10}")
        else:
            print(f"\n  {'Method':<16} {perf_label:>10}")
            print(f"  {'-' * 16} {'-' * 10}")

        for method in methods_found:
            vals = _final_metric(task_data[method], perf_key, agg=perf_agg)
            if not vals:
                continue
            soft_str = _fmt(vals, is_chrf)
            if has_l0:
                if method == "l0_reft":
                    hard_vals = _final_metric(task_data[method], hard_key, agg=perf_agg)
                    hard_str = _fmt(hard_vals, is_chrf)
                    sp_vals = _final_metric(
                        task_data[method], "sparsity_frac", agg="last"
                    )
                    sp_str = f"{np.mean(sp_vals) * 100:.1f}%" if sp_vals else "-"
                else:
                    hard_str = "-"
                    sp_str = "-"
                print(
                    f"  {METHOD_LABELS.get(method, method):<16} {soft_str:>10}   {hard_str:>15}   {sp_str:>10}"
                )
            else:
                print(f"  {METHOD_LABELS.get(method, method):<16} {soft_str:>10}")
        print()

        plot_training_curves(task, task_data, "train_loss", "Train loss")

        if task == "paraphrase":
            plot_training_curves(task, task_data, "dev_acc", "Dev accuracy")
            plot_training_curves(task, task_data, "dev_f1", "Dev F1")

        plot_l0_sparsity(task, task_data)
        plot_l0_loss_decomposition(task, task_data)

    for task, task_pareto in sorted(pareto.items()):
        lambdas_found = sorted(task_pareto.keys())
        print(f"\n{task} Pareto: lambdas {lambdas_found}")
        plot_pareto(task, task_pareto)

    print(f"\nAll plots saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
