import contextlib
import os

import numpy as np
import torch

import matplotlib.pyplot as plt
from hard_concrete_direft import LowRankIntervention as HardConcreteLowRankIntervention


def _n_active(gates):
    return int((gates > 0.5).sum())


def _eval_gate(gate):
    return gate().cpu().numpy() if gate is not None else np.zeros(0)


def _w2_norm(W2):
    if W2 is None:
        return np.zeros(0)
    return torch.linalg.norm(W2.view(W2.shape[0], -1), dim=1).cpu().numpy()


def collect_layer_data(model):
    layer_data = []
    for m in model.modules():
        if not isinstance(m, HardConcreteLowRankIntervention):
            continue

        was_training = m.training
        m.eval()
        with torch.no_grad():
            prefix_gates = _eval_gate(m.prefix_gates if m.has_prefix else None)
            suffix_gates = _eval_gate(m.suffix_gates if m.has_suffix else None)
            prefix_norms = _w2_norm(m.prefix_W2 if m.has_prefix else None)
            suffix_norms = _w2_norm(m.suffix_W2 if m.has_suffix else None)
        if was_training:
            m.train()

        layer_data.append(
            {
                "prefix_gates": prefix_gates,
                "suffix_gates": suffix_gates,
                "prefix_norms": prefix_norms,
                "suffix_norms": suffix_norms,
                "prefix_positions": m.prefix_positions.cpu().numpy(),
                "suffix_positions": m.suffix_positions.cpu().numpy(),
            }
        )
    return layer_data


def _sparsity_counts(layer_data):
    total = sum(len(r["prefix_gates"]) + len(r["suffix_gates"]) for r in layer_data)
    active = sum(
        _n_active(r["prefix_gates"]) + _n_active(r["suffix_gates"]) for r in layer_data
    )
    return active, total


def get_sparsity_frac(layer_data):
    active, total = _sparsity_counts(layer_data)
    return 1.0 - (active / total)


def get_mean_gate_value(layer_data):
    all_gates = np.concatenate(
        [r["prefix_gates"] for r in layer_data]
        + [r["suffix_gates"] for r in layer_data]
    )
    return float(all_gates.mean())


@contextlib.contextmanager
def hard_gate_eval(model, threshold=0.5):
    gate_modules = [
        m for m in model.modules() if isinstance(m, HardConcreteLowRankIntervention)
    ]

    saved = {}
    for intervention in gate_modules:
        for attr in ("prefix_gates", "suffix_gates"):
            gates = getattr(intervention, attr, None)
            if gates is None:
                continue
            saved[gates] = gates.log_alpha.data.clone()
            was_training = gates.training
            gates.eval()
            with torch.no_grad():
                gate_vals = gates()
            if was_training:
                gates.train()
            hard = torch.where(
                gate_vals > threshold,
                torch.full_like(gates.log_alpha, 1000.0),
                torch.full_like(gates.log_alpha, -1000.0),
            )
            gates.log_alpha.data.copy_(hard)

    try:
        yield
    finally:
        for gates, original in saved.items():
            gates.log_alpha.data.copy_(original)


def log_sparsity(layer_data):
    n_active, n_total = _sparsity_counts(layer_data)
    sparsity = 100.0 * (1 - n_active / n_total)
    return f"gates {n_active}/{n_total} active ({sparsity:.1f}% sparse)"


def print_sparsity_report(layer_data):
    n_active, n_total = _sparsity_counts(layer_data)
    sparsity = 100.0 * (1 - n_active / n_total)

    separator = "-" * 62
    print(f"\n{separator}")
    print(f"  Gate Sparsity Report")
    print(
        f"  {n_active}/{n_total} gates active  "
        f"({100 - sparsity:.1f}% active | {sparsity:.1f}% pruned)"
    )
    print(separator)
    print(f"  {'Layer':>5}   {'Prefix':>12}   {'Suffix':>12}   {'Layer total':>11}")
    print(separator)
    for i, r in enumerate(layer_data):
        n_active_prefix_gates = _n_active(r["prefix_gates"])
        n_prefix_gates = len(r["prefix_gates"])
        n_active_suffix_gates = _n_active(r["suffix_gates"])
        n_suffix_gates = len(r["suffix_gates"])
        prefix = f"{n_active_prefix_gates}/{n_prefix_gates}"
        suffix = f"{n_active_suffix_gates}/{n_suffix_gates}"
        n_active_layer = n_active_prefix_gates + n_active_suffix_gates
        n_layer_gates = n_prefix_gates + n_suffix_gates
        bar_length = 12
        if n_layer_gates:
            filled = round(bar_length * n_active_layer / n_layer_gates)
        else:
            filled = 0
        bar = "#" * filled + "." * (bar_length - filled)
        print(
            f"  {i:>5}   {prefix:>12}   {suffix:>12}   {n_active_layer}/{n_layer_gates}  {bar}"
        )
    print(separator + "\n")


def _make_gate_matrix(layer_data):
    n_layers = len(layer_data)
    n_prefix = len(layer_data[0]["prefix_gates"])
    n_suffix = len(layer_data[0]["suffix_gates"])

    gate_matrix = np.zeros((n_layers, n_prefix + n_suffix))
    for i, r in enumerate(layer_data):
        gate_matrix[i, :n_prefix] = r["prefix_gates"]
        gate_matrix[i, n_prefix:] = r["suffix_gates"]

    prefix_labels = [f"prefix[{p}]" for p in layer_data[0]["prefix_positions"]]
    suffix_labels = [f"suffix[{p}]" for p in layer_data[0]["suffix_positions"]]
    return gate_matrix, prefix_labels, suffix_labels, n_prefix, n_suffix


def plot_gate_heatmap(layer_data, save_path="predictions/gate_heatmap.png"):
    gate_matrix, prefix_labels, suffix_labels, n_prefix, n_suffix = _make_gate_matrix(
        layer_data
    )
    n_layers, n_positions = gate_matrix.shape

    fig, ax = plt.subplots(figsize=(max(8, n_positions * 0.8), max(6, n_layers * 0.5)))
    im = ax.imshow(gate_matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="$P(\\mathrm{active})$", shrink=0.8)

    ax.set_xticks(range(n_positions))
    ax.set_xticklabels(
        prefix_labels + suffix_labels, rotation=45, ha="right", fontsize=9
    )
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"Layer {i}" for i in range(n_layers)], fontsize=9)

    if n_prefix > 0 and n_suffix > 0:
        ax.axvline(
            x=n_prefix - 0.5, color="black", linewidth=1.5, linestyle="--", alpha=0.5
        )
        ax.text(
            n_prefix / 2 - 0.5, -1.5, "Prefix", ha="center", fontsize=10, style="italic"
        )
        ax.text(
            n_prefix + n_suffix / 2 - 0.5,
            -1.5,
            "Suffix",
            ha="center",
            fontsize=10,
            style="italic",
        )

    for row in range(n_layers):
        for col in range(n_positions):
            gate_value = gate_matrix[row, col]
            if 0.2 < gate_value < 0.8:
                color = "black"
            else:
                color = "white"
            ax.text(
                col,
                row,
                f"{gate_value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=color,
            )

    ax.set_title("$L_0$ ReFT gate activity  (green = active, red = pruned)")
    ax.set_xlabel("Intervention position")
    ax.set_ylabel("Transformer layer")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gate heatmap saved to {save_path}")


def plot_intervention_scale(layer_data, save_path="predictions/intervention_scale.png"):
    gate_matrix, prefix_labels, suffix_labels, n_prefix, n_suffix = _make_gate_matrix(
        layer_data
    )
    n_layers, n_positions = gate_matrix.shape

    norm_matrix = np.zeros_like(gate_matrix)
    for i, r in enumerate(layer_data):
        norm_matrix[i, :n_prefix] = r["prefix_norms"]
        norm_matrix[i, n_prefix:] = r["suffix_norms"]
    scale_matrix = gate_matrix * norm_matrix

    fig, ax = plt.subplots(figsize=(max(8, n_positions * 0.8), max(6, n_layers * 0.5)))
    im = ax.imshow(scale_matrix, aspect="auto", cmap="Blues")
    plt.colorbar(im, ax=ax, label="$g \\cdot \\|W_2\\|_F$", shrink=0.8)

    ax.set_xticks(range(n_positions))
    ax.set_xticklabels(
        prefix_labels + suffix_labels, rotation=45, ha="right", fontsize=9
    )
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"Layer {i}" for i in range(n_layers)], fontsize=9)

    if n_prefix > 0 and n_suffix > 0:
        ax.axvline(
            x=n_prefix - 0.5, color="white", linewidth=1.5, linestyle="--", alpha=0.7
        )
        ax.text(
            n_prefix / 2 - 0.5, -1.5, "Prefix", ha="center", fontsize=10, style="italic"
        )
        ax.text(
            n_prefix + n_suffix / 2 - 0.5,
            -1.5,
            "Suffix",
            ha="center",
            fontsize=10,
            style="italic",
        )

    if scale_matrix.max() > 0:
        vmax = scale_matrix.max()
    else:
        vmax = 1.0
    for row in range(n_layers):
        for col in range(n_positions):
            scale_value = scale_matrix[row, col]
            if scale_value > 0.5 * vmax:
                color = "white"
            else:
                color = "black"
            ax.text(
                col,
                row,
                f"{scale_value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=color,
            )

    ax.set_title("Effective intervention scale  ($g \\cdot \\|W_2\\|_F$)")
    ax.set_xlabel("Intervention position")
    ax.set_ylabel("Transformer layer")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Intervention scale plot saved to {save_path}")
