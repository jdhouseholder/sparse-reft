#!/usr/bin/env python3

import argparse
import numpy as np
from plot_results import (
    discover_metrics,
    _final_metric,
    _methods_present,
    METHOD_ORDER,
    METHOD_LABELS,
)


def _fmt(vals, decimals=2):
    """Format mean +/- std, or just mean for single seed."""
    if not vals:
        return "--"
    m = np.mean(vals)
    if len(vals) > 1:
        return f"{m:.{decimals}f} $\\pm$ {np.std(vals):.{decimals}f}"
    return f"{m:.{decimals}f}"


def _fmt_pct(vals):
    if not vals:
        return "--"
    m = np.mean(vals) * 100
    if len(vals) > 1:
        return f"{m:.1f}\\% $\\pm$ {np.std(vals) * 100:.1f}\\%"
    return f"{m:.1f}\\%"


def _bold_col(rows, col, higher_is_better=True):
    """In-place bold the best numeric value in a column."""
    parsed = []
    for r in rows:
        cell = r[col]
        if cell == "--":
            parsed.append(None)
            continue
        try:
            parsed.append(float(cell.split("$\\pm$")[0].rstrip("\\%").strip()))
        except ValueError:
            parsed.append(None)

    valid = [(i, v) for i, v in enumerate(parsed) if v is not None]
    if not valid:
        return
    best_i = (max if higher_is_better else min)(valid, key=lambda x: x[1])[0]
    rows[best_i][col] = "\\textbf{" + rows[best_i][col] + "}"


def _render(caption, headers, rows, label=None):
    n_cols = len(headers)
    col_spec = "l" + "c" * (n_cols - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
    ]
    if label:
        lines.append(f"\\label{{{label}}}")
    lines += [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def sonnet_table(task_data):
    methods = _methods_present(task_data)
    has_l0 = "l0_reft" in task_data

    rows = []
    for method in methods:
        label = METHOD_LABELS.get(method, method)
        sd = task_data[method]
        chrf = _fmt(_final_metric(sd, "chrf"))

        if has_l0 and method == "l0_reft":
            hard = _fmt(_final_metric(sd, "chrf_hard"))
            sp = _fmt_pct(_final_metric(sd, "sparsity_frac", agg="last"))
            rows.append([label, chrf, hard, sp])
        elif has_l0:
            rows.append([label, chrf, "--", "--"])
        else:
            rows.append([label, chrf])

    if has_l0:
        _bold_col(rows, 1)
        _bold_col(rows, 2)
        _bold_col(rows, 3, higher_is_better=True)
        headers = ["Method", "ChrF", "ChrF (pruned)", "Sparsity"]
    else:
        _bold_col(rows, 1)
        headers = ["Method", "ChrF"]

    return _render(
        "Sonnet generation results on held-out dev set.",
        headers,
        rows,
        label="tab:sonnet",
    )


def paraphrase_table(task_data):
    methods = _methods_present(task_data)
    has_l0 = "l0_reft" in task_data

    rows = []
    for method in methods:
        label = METHOD_LABELS.get(method, method)
        sd = task_data[method]
        acc = _fmt(_final_metric(sd, "dev_acc", agg="max"), decimals=3)
        f1 = _fmt(_final_metric(sd, "dev_f1", agg="max"), decimals=3)

        if has_l0 and method == "l0_reft":
            hard_acc = _fmt(_final_metric(sd, "dev_acc_hard"), decimals=3)
            sp = _fmt_pct(_final_metric(sd, "sparsity_frac", agg="last"))
            rows.append([label, acc, f1, hard_acc, sp])
        elif has_l0:
            rows.append([label, acc, f1, "--", "--"])
        else:
            rows.append([label, acc, f1])

    if has_l0:
        _bold_col(rows, 1)
        _bold_col(rows, 2)
        _bold_col(rows, 3)
        _bold_col(rows, 4, higher_is_better=True)
        headers = ["Method", "Accuracy", "F1", "Acc (pruned)", "Sparsity"]
    else:
        _bold_col(rows, 1)
        _bold_col(rows, 2)
        headers = ["Method", "Accuracy", "F1"]

    return _render(
        "Paraphrase detection results on Quora dev set.",
        headers,
        rows,
        label="tab:paraphrase",
    )


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX results tables")
    parser.add_argument(
        "--task",
        nargs="+",
        choices=["sonnet", "paraphrase"],
        help="Tasks to include (default: all found)",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="Seeds to include (default: all found)"
    )
    parser.add_argument("--sonnet_lambda", type=float, default=2.5)
    parser.add_argument("--para_lambda", type=float, default=0.3)
    parser.add_argument(
        "-o", "--output", type=str, default=None, help="Write to file instead of stdout"
    )
    args = parser.parse_args()

    task_filter = set(args.task) if args.task else None
    seed_filter = set(args.seeds) if args.seeds else None
    l0_lambdas = {"sonnet": args.sonnet_lambda, "paraphrase": args.para_lambda}

    data = discover_metrics(
        task_filter=task_filter, seed_filter=seed_filter, l0_lambdas=l0_lambdas
    )

    if not data:
        print("No metrics found in metrics/ directory.")
        return

    tables = []
    for task, task_data in sorted(data.items()):
        if task == "sonnet":
            tables.append(sonnet_table(task_data))
        else:
            tables.append(paraphrase_table(task_data))

    output = "\n\n".join(tables) + "\n"

    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        print(f"Tables written to {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
