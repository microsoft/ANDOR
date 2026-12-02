#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Render width-sweep plots from the markdown reports in results/reports.

Zero-shot plots use test width on the x-axis because zero-shot models have no
training width. Fine-tuning plots use training width on the x-axis, with one
line per test width.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, LinearLocator, MaxNLocator

RESULTS = Path(__file__).resolve().parents[1] / "results"
REPORTS = RESULTS / "reports"
PLOTS = RESULTS / "plots"
MULTI_VECTOR_LINEWIDTH = 3.5
SINGLE_VECTOR_LINEWIDTH = 1.0

RECALL_METRICS = [
    "recall@1",
    "recall@2",
    "recall@5",
    "recall@10",
    "recall@50",
    "recall@100",
]
NDCG_METRICS = [
    "ndcg@1",
    "ndcg@2",
    "ndcg@5",
    "ndcg@10",
    "ndcg@50",
    "ndcg@100",
]
OTHER_METRICS = ["mrr", "avg_first_relevant_rank_within_max_k"]
ALL_METRICS = RECALL_METRICS + NDCG_METRICS + OTHER_METRICS

METRIC_GROUP = {
    **{m: "recall" for m in RECALL_METRICS},
    **{m: "ndcg" for m in NDCG_METRICS},
    **{m: "other" for m in OTHER_METRICS},
}

METRIC_LABEL = {
    **{metric: metric.replace("recall", "Recall") for metric in RECALL_METRICS},
    **{metric: metric.replace("ndcg", "nDCG") for metric in NDCG_METRICS},
    "avg_first_relevant_rank_within_max_k": "Average First Relevant Rank",
    "mrr": "MRR",
}

ZERO_SHOT_MULTI_VECTOR_MODELS = {
    "gte-moderncolbert-v1",
    "jina-embeddings-v4-mv",
}

# Fine-tuning families to plot, keyed by the report heading. ColBERT is
# restricted to the one-positive objective and Jina to the joint runs.
FINETUNE_FAMILIES = {
    "GTE ModernColBERT v1 (MV)": (
        "colbert-mv-one-positive-hardneg",
        "GTE ModernColBERT v1 (MV) - one-positive hard-negative",
    ),
    "Jina Embeddings v4 joint (MV)": (
        "jina-v4-joint-mv-multi-positive-hardneg",
        "Jina Embeddings v4 joint (MV) - multi-positive hard-negative",
    ),
    "Jina Embeddings v4 joint (SV)": (
        "jina-v4-joint-sv-multi-positive-hardneg",
        "Jina Embeddings v4 joint (SV) - multi-positive hard-negative",
    ),
    "Qwen3 Embedding 0.6B (SV)": (
        "qwen3-embedding-0.6b-sv-multi-positive-hardneg",
        "Qwen3 Embedding 0.6B (SV) - multi-positive hard-negative",
    ),
    "Snowflake Arctic Embed L v2 (SV)": (
        "snowflake-arctic-embed-l-v2-sv-multi-positive-hardneg",
        "Snowflake Arctic Embed L v2 (SV) - multi-positive hard-negative",
    ),
}

FIGURE_1_METRICS = ["recall@2", "recall@10", "recall@100"]
FIGURE_1_FAMILIES = {
    "MV": "Jina Embeddings v4 joint (MV)",
    "SV": "Jina Embeddings v4 joint (SV)",
}
FIGURE_1_ZERO_SHOT_MODELS = {
    "MV": "jina-embeddings-v4-mv",
    "SV": "jina-embeddings-v4-sv",
}
JINA_TRAIN_WIDTHS = [5.5, 6.5, 7.5, 8.5, 9.5]
JINA_TEST_WIDTHS = [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5]
FIGURE_5_TEST_WIDTH = 3.5
FIGURE_2_MODELS = {
    "Qwen3 Embedding 0.6B": "qwen3-embedding-0.6b",
    "Snowflake Arctic Embed L v2": "snowflake-arctic-embed-l-v2",
    "Cohere Embed v4": "cohere-embed-v4",
    "OpenAI Text Embedding 3 Large": "openai-text-embedding-3-large-1",
    "GTE ModernColBERT v1": "gte-moderncolbert-v1",
}
FIGURE_3_FAMILIES = {
    "Qwen3 Embedding 0.6B": "Qwen3 Embedding 0.6B (SV)",
    "Snowflake Arctic Embed L v2": "Snowflake Arctic Embed L v2 (SV)",
    "GTE ModernColBERT v1": "GTE ModernColBERT v1 (MV)",
}
def width_value(token: str) -> float:
    """Convert a width slug such as ``mean_10_5`` into ``10.5``."""
    match = re.fullmatch(r"mean_(\d+)_(\d+)", token)
    if not match:
        raise ValueError(f"unrecognised width token: {token}")
    return float(f"{match.group(1)}.{match.group(2)}")


def split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_tables(path: Path) -> list[tuple[list[str], list[str], list[dict[str, str]]]]:
    """Return ``(heading_stack, header, rows)`` for every markdown table."""
    tables: list[tuple[list[str], list[str], list[dict[str, str]]]] = []
    headings: list[str] = []
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    context: list[str] = []

    def flush() -> None:
        nonlocal header, rows
        if header and rows:
            tables.append((context, header, rows))
        header, rows = None, []

    for line in path.read_text().splitlines():
        if line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            headings = headings[: level - 1]
            headings.append(line[level:].strip())
            context = list(headings)
            continue
        if line.startswith("|"):
            cells = split_row(line)
            if header is None:
                header = cells
                context = list(headings)
            elif set("".join(cells)) <= set("-: "):
                continue
            else:
                rows.append(dict(zip(header, cells)))
            continue
        if header is not None:
            flush()
    flush()
    return tables


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def metric_axis_label(metric: str) -> str:
    return METRIC_LABEL.get(metric, metric)


def load_jina_joint_results() -> tuple[
    dict[str, dict[float, dict[float, dict[str, str]]]],
    dict[str, dict[float, dict[str, str]]],
]:
    family_to_mode = {family: mode for mode, family in FIGURE_1_FAMILIES.items()}
    fine_tuned: dict[str, dict[float, dict[float, dict[str, str]]]] = {}
    for context, header, rows in parse_tables(REPORTS / "finetuned-hardneg.md"):
        if "All artifacts" not in context or "Train" not in header:
            continue
        mode = family_to_mode.get(context[-1])
        if mode is None:
            continue
        for row in rows:
            if (
                row.get("Grid") != "canonical"
                or row.get("COMPLETE") != "yes"
                or row.get("Step") != "6250"
            ):
                continue
            train = width_value(row["Train"])
            test = width_value(row["Test"])
            fine_tuned.setdefault(mode, {}).setdefault(train, {})[test] = row

    model_to_mode = {
        model: mode for mode, model in FIGURE_1_ZERO_SHOT_MODELS.items()
    }
    zero_shot: dict[str, dict[float, dict[str, str]]] = {}
    for context, header, rows in parse_tables(REPORTS / "zero-shot-width-sweep.md"):
        if not context or not context[-1].endswith("width sweep"):
            continue
        if "Test width" not in header or "Model" not in header:
            continue
        for row in rows:
            mode = model_to_mode.get(row["Model"])
            if mode is None or row.get("COMPLETE") != "yes":
                continue
            zero_shot.setdefault(mode, {})[width_value(row["Test width"])] = row

    for mode in FIGURE_1_FAMILIES:
        assert sorted(fine_tuned[mode]) == JINA_TRAIN_WIDTHS
        assert sorted(zero_shot[mode]) == JINA_TEST_WIDTHS
        for train in JINA_TRAIN_WIDTHS:
            assert sorted(fine_tuned[mode][train]) == JINA_TEST_WIDTHS

    return fine_tuned, zero_shot


def load_jina_separate_results() -> dict[
    str, dict[float, dict[float, dict[str, str]]]
]:
    family_to_mode = {
        "Jina Embeddings v4 separate (SV)": "SV",
        "Jina Embeddings v4 separate (MV)": "MV",
    }
    fine_tuned: dict[str, dict[float, dict[float, dict[str, str]]]] = {}
    for context, header, rows in parse_tables(
        REPORTS / "finetuned-jina-separate.md"
    ):
        if "All evaluation artifacts" not in context or "Train" not in header:
            continue
        mode = family_to_mode.get(context[-1])
        if mode is None:
            continue
        for row in rows:
            if row.get("COMPLETE") != "yes" or row.get("Step") != "6250":
                continue
            train = width_value(row["Train"])
            test = width_value(row["Test"])
            fine_tuned.setdefault(mode, {}).setdefault(train, {})[test] = row

    for mode in ("MV", "SV"):
        assert sorted(fine_tuned[mode]) == JINA_TRAIN_WIDTHS
        for train in JINA_TRAIN_WIDTHS:
            assert sorted(fine_tuned[mode][train]) == JINA_TEST_WIDTHS
    return fine_tuned


def plot_zero_shot() -> int:
    tables = parse_tables(REPORTS / "zero-shot-width-sweep.md")
    per_model: dict[str, dict[float, dict[str, str]]] = {}
    for context, header, rows in tables:
        if not context or not context[-1].endswith("width sweep"):
            continue
        if "Test width" not in header or "Model" not in header:
            continue
        for row in rows:
            if row["Model"] == "qwen3-embedding-4b":
                continue
            per_model.setdefault(row["Model"], {})[width_value(row["Test width"])] = row

    models = sorted(per_model)
    widths = sorted({width for by_width in per_model.values() for width in by_width})
    written = 0
    for metric in ALL_METRICS:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        for model in models:
            by_width = per_model[model]
            model_widths = [width for width in widths if width in by_width]
            ax.plot(
                model_widths,
                [float(by_width[width][metric]) for width in model_widths],
                marker="x" if model in ZERO_SHOT_MULTI_VECTOR_MODELS else "o",
                linestyle=":" if model in ZERO_SHOT_MULTI_VECTOR_MODELS else "-",
                linewidth=(
                    MULTI_VECTOR_LINEWIDTH
                    if model in ZERO_SHOT_MULTI_VECTOR_MODELS
                    else SINGLE_VECTOR_LINEWIDTH
                ),
                label=model,
            )
        label = metric_axis_label(metric)
        ax.set_xlabel("Test Width")
        ax.set_ylabel(label)
        ax.set_title(f"Zero-shot {label} vs Test Width")
        ax.set_xticks(widths)
        if metric != "avg_first_relevant_rank_within_max_k":
            ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(title="Model", fontsize=7, ncol=2, alignment="center")
        stem = metric.replace("@", "_at_")
        save(fig, PLOTS / "zero-shot" / METRIC_GROUP[metric] / f"{stem}.png")
        written += 1
    return written


def plot_figure_1() -> int:
    fine_tuned, zero_shot = load_jina_joint_results()
    styles = {
        "MV": {
            "color": "tab:red",
            "marker": "o",
            "linewidth": MULTI_VECTOR_LINEWIDTH,
        },
        "SV": {
            "color": "tab:blue",
            "marker": "x",
            "linewidth": SINGLE_VECTOR_LINEWIDTH,
        },
    }
    written = 0
    for train in JINA_TRAIN_WIDTHS:
        train_slug = f"mean_{str(train).replace('.', '_')}"
        for scale, fixed_range in (("autoscaled", False), ("fixed-0-1", True)):
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
            for ax, metric in zip(axes, FIGURE_1_METRICS):
                for mode in ("MV", "SV"):
                    style = styles[mode]
                    ax.plot(
                        JINA_TEST_WIDTHS,
                        [
                            float(fine_tuned[mode][train][test][metric])
                            for test in JINA_TEST_WIDTHS
                        ],
                        color=style["color"],
                        marker=style["marker"],
                        linestyle="-",
                        label=f"{mode} fine-tuned",
                        linewidth=style["linewidth"],
                    )
                    ax.plot(
                        JINA_TEST_WIDTHS,
                        [float(zero_shot[mode][test][metric]) for test in JINA_TEST_WIDTHS],
                        color=style["color"],
                        marker=style["marker"],
                        linestyle=":",
                        label=f"{mode} zero-shot",
                        linewidth=style["linewidth"],
                    )
                label = metric_axis_label(metric)
                ax.set_xlabel("Test Width", fontsize=16)
                ax.set_ylabel(label, fontsize=16)
                ax.set_xticks(JINA_TEST_WIDTHS)
                ax.tick_params(axis="both", labelsize=14)
                if fixed_range:
                    ax.set_ylim(0, 1)
                else:
                    ax.set_ylim(bottom=0)
                ax.yaxis.set_major_locator(LinearLocator(4))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.grid(True, alpha=0.3)

            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.99),
                ncol=4,
                fontsize=16,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.85))
            save(
                fig,
                PLOTS
                / "figure-1"
                / "jina-v4-joint"
                / train_slug
                / f"{scale}.pdf",
            )
            written += 1
    return written


def plot_figure_2() -> int:
    model_to_label = {model: label for label, model in FIGURE_2_MODELS.items()}
    data: dict[str, dict[float, dict[str, str]]] = {}
    for context, header, rows in parse_tables(REPORTS / "zero-shot-width-sweep.md"):
        if not context or not context[-1].endswith("width sweep"):
            continue
        if "Test width" not in header or "Model" not in header:
            continue
        for row in rows:
            label = model_to_label.get(row["Model"])
            if label is None or row.get("COMPLETE") != "yes":
                continue
            data.setdefault(label, {})[width_value(row["Test width"])] = row

    tests = [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5]
    for label in FIGURE_2_MODELS:
        assert sorted(data[label]) == tests

    colors = {
        "Qwen3 Embedding 0.6B": "tab:blue",
        "Snowflake Arctic Embed L v2": "tab:orange",
        "Cohere Embed v4": "tab:green",
        "OpenAI Text Embedding 3 Large": "tab:purple",
        "GTE ModernColBERT v1": "tab:red",
    }
    legend_labels = {
        "Qwen3 Embedding 0.6B": "Qwen3\nEmbedding 0.6B",
        "Snowflake Arctic Embed L v2": "Snowflake Arctic\nEmbed L v2",
        "Cohere Embed v4": "Cohere\nEmbed v4",
        "OpenAI Text Embedding 3 Large": "OpenAI\nText Embedding 3 Large",
        "GTE ModernColBERT v1": "GTE\nModernColBERT v1",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    for ax, metric in zip(axes, FIGURE_1_METRICS):
        for label in FIGURE_2_MODELS:
            values = [float(data[label][test][metric]) for test in tests]
            if label == "GTE ModernColBERT v1":
                ax.plot(
                    tests,
                    values,
                    color=colors[label],
                    marker="o",
                    linewidth=MULTI_VECTOR_LINEWIDTH,
                    label=legend_labels[label],
                )
            else:
                ax.plot(
                    tests,
                    values,
                    color=colors[label],
                    marker="x",
                    linewidth=SINGLE_VECTOR_LINEWIDTH,
                    label=legend_labels[label],
                )
        metric_label = metric_axis_label(metric)
        ax.set_xlabel("Test Width", fontsize=16)
        ax.set_ylabel(metric_label, fontsize=16)
        ax.set_xticks(tests)
        ax.tick_params(axis="both", labelsize=14)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(LinearLocator(4))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    save(fig, PLOTS / "figure-2" / "zero-shot" / "autoscaled.pdf")
    return 1


def plot_figure_3() -> int:
    family_to_label = {
        family: label for label, family in FIGURE_3_FAMILIES.items()
    }
    data: dict[str, dict[float, dict[float, dict[str, str]]]] = {}
    for context, header, rows in parse_tables(REPORTS / "finetuned-hardneg.md"):
        if "All artifacts" not in context or "Train" not in header:
            continue
        label = family_to_label.get(context[-1])
        if label is None:
            continue
        for row in rows:
            if (
                row.get("Grid") != "canonical"
                or row.get("COMPLETE") != "yes"
                or row.get("Step") != "6250"
            ):
                continue
            train = width_value(row["Train"])
            test = width_value(row["Test"])
            data.setdefault(label, {}).setdefault(train, {})[test] = row

    trains = [5.5, 6.5, 7.5, 8.5, 9.5]
    tests = [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5]
    for label in FIGURE_3_FAMILIES:
        assert sorted(data[label]) == trains
        for train in trains:
            assert sorted(data[label][train]) == tests

    colors = {
        "Qwen3 Embedding 0.6B": "tab:blue",
        "Snowflake Arctic Embed L v2": "tab:orange",
        "GTE ModernColBERT v1": "tab:red",
    }
    for train in trains:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
        for ax, metric in zip(axes, FIGURE_1_METRICS):
            for label in FIGURE_3_FAMILIES:
                values = [float(data[label][train][test][metric]) for test in tests]
                if label == "GTE ModernColBERT v1":
                    ax.plot(
                        tests,
                        values,
                        color=colors[label],
                        marker="o",
                        linewidth=MULTI_VECTOR_LINEWIDTH,
                        label=label,
                    )
                else:
                    ax.plot(
                        tests,
                        values,
                        color=colors[label],
                        marker="x",
                        linewidth=SINGLE_VECTOR_LINEWIDTH,
                        label=label,
                    )
            metric_label = metric_axis_label(metric)
            ax.set_xlabel("Test Width", fontsize=16)
            ax.set_ylabel(metric_label, fontsize=16)
            ax.set_xticks(tests)
            ax.tick_params(axis="both", labelsize=14)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(LinearLocator(4))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.grid(True, alpha=0.3)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=3,
            fontsize=14,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        train_slug = f"mean_{str(train).replace('.', '_')}"
        save(
            fig,
            PLOTS / "figure-3" / "fine-tuned" / train_slug / "autoscaled.pdf",
        )
    return len(trains)


def plot_figure_4() -> int:
    family_to_label = {
        family: label for label, family in FIGURE_3_FAMILIES.items()
    }
    values: dict[str, dict[float, dict[float, float]]] = {}
    for context, header, rows in parse_tables(REPORTS / "finetuned-hardneg.md"):
        if "All artifacts" not in context or "Train" not in header:
            continue
        label = family_to_label.get(context[-1])
        if label is None:
            continue
        for row in rows:
            if (
                row.get("Grid") != "canonical"
                or row.get("COMPLETE") != "yes"
                or row.get("Step") != "6250"
            ):
                continue
            test = width_value(row["Test"])
            train = width_value(row["Train"])
            values.setdefault(label, {}).setdefault(test, {})[train] = float(
                row["recall@100"]
            )

    trains = [5.5, 6.5, 7.5, 8.5, 9.5]
    tests = JINA_TEST_WIDTHS
    for label in FIGURE_3_FAMILIES:
        assert sorted(values[label]) == tests
        for test in tests:
            assert sorted(values[label][test]) == trains

    colors = {
        "Qwen3 Embedding 0.6B": "tab:blue",
        "Snowflake Arctic Embed L v2": "tab:orange",
        "GTE ModernColBERT v1": "tab:red",
    }
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
    for ax, test in zip(axes.flat, tests):
        for label in FIGURE_3_FAMILIES:
            ax.plot(
                trains,
                [values[label][test][train] for train in trains],
                color=colors[label],
                marker="o" if label == "GTE ModernColBERT v1" else "x",
                linewidth=(
                    MULTI_VECTOR_LINEWIDTH
                    if label == "GTE ModernColBERT v1"
                    else SINGLE_VECTOR_LINEWIDTH
                ),
                label=label,
            )
        ax.set_title(f"Test Width {test:g}", fontsize=11)
        ax.set_xticks(trains)
        ax.tick_params(axis="both", labelsize=10)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Training Width", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel("Recall@100", fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.0, w_pad=0.8)
    save(
        fig,
        PLOTS / "appendix" / "training-width-sweep-all-tests.pdf",
    )
    return 1


def plot_figure_5_split() -> int:
    joint, zero_shot = load_jina_joint_results()
    cutoffs = [2, 10, 100]
    group_centers = [0, 2.4, 4.8]
    colors = {"SV": "tab:blue", "MV": "tab:red"}

    for train in JINA_TRAIN_WIDTHS:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), sharey=True)
        for ax, metric_group, label in zip(
            axes, ("recall", "ndcg"), ("Recall", "nDCG")
        ):
            for center, cutoff in zip(group_centers, cutoffs):
                for offset, mode in ((-0.45, "SV"), (0.45, "MV")):
                    metric = f"{metric_group}@{cutoff}"
                    baseline = float(zero_shot[mode][FIGURE_5_TEST_WIDTH][metric])
                    final = float(
                        joint[mode][train][FIGURE_5_TEST_WIDTH][metric]
                    )
                    assert 0 <= baseline <= final <= 1
                    ax.bar(
                        center + offset,
                        baseline,
                        width=0.8,
                        color=colors[mode],
                        edgecolor=colors[mode],
                        linewidth=1.2,
                        alpha=0.35,
                    )
                    ax.bar(
                        center + offset,
                        final - baseline,
                        width=0.8,
                        bottom=baseline,
                        color=colors[mode],
                        edgecolor=colors[mode],
                        linewidth=1.2,
                        alpha=0.95,
                    )

            ax.set_xlabel(label, fontsize=20)
            ax.set_xticks(group_centers, ["@2", "@10", "@100"])
            ax.tick_params(axis="both", labelsize=18)
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_locator(LinearLocator(4))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.grid(True, axis="y", alpha=0.3)
            ax.set_axisbelow(True)

        axes[0].set_ylabel("Score", fontsize=20)
        fig.legend(
            handles=[
                Patch(facecolor="tab:blue", edgecolor="tab:blue", label="SV"),
                Patch(facecolor="tab:red", edgecolor="tab:red", label="MV"),
                Patch(
                    facecolor="0.5",
                    edgecolor="0.35",
                    alpha=0.35,
                    label="Zero-shot baseline",
                ),
                Patch(
                    facecolor="0.5",
                    edgecolor="0.35",
                    alpha=0.95,
                    label="Fine-tuning gain",
                ),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=4,
            fontsize=16,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        train_slug = f"mean_{str(train).replace('.', '_')}"
        save(
            fig,
            PLOTS
            / "figure-5"
            / "jina-v4-joint"
            / "test-mean_3_5"
            / f"train-{train_slug}.pdf",
        )

    return len(JINA_TRAIN_WIDTHS)


def plot_appendix_width_sweeps() -> int:
    tests = JINA_TEST_WIDTHS
    metric_groups = {
        "recall": FIGURE_1_METRICS,
        "ndcg": ["ndcg@2", "ndcg@10", "ndcg@100"],
        "mrr": ["mrr"],
    }
    tick_fontsize = 10
    label_fontsize = 11
    legend_fontsize = 12
    model_colors = {
        "Qwen3 Embedding 0.6B": "tab:blue",
        "Snowflake Arctic Embed L v2": "tab:orange",
        "GTE ModernColBERT v1": "tab:red",
    }
    family_to_label = {
        family: label for label, family in FIGURE_3_FAMILIES.items()
    }
    model_data: dict[str, dict[float, dict[float, dict[str, str]]]] = {}
    for context, header, rows in parse_tables(REPORTS / "finetuned-hardneg.md"):
        if "All artifacts" not in context or "Train" not in header:
            continue
        label = family_to_label.get(context[-1])
        if label is None:
            continue
        for row in rows:
            if (
                row.get("Grid") != "canonical"
                or row.get("COMPLETE") != "yes"
                or row.get("Step") != "6250"
            ):
                continue
            train = width_value(row["Train"])
            test = width_value(row["Test"])
            model_data.setdefault(label, {}).setdefault(train, {})[test] = row

    def finish_grid(
        fig: plt.Figure,
        legend_axis: plt.Axes,
        legend_columns: int,
        path: Path,
        content_top: float = 0.96,
    ) -> None:
        handles, labels = legend_axis.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=legend_columns,
            fontsize=legend_fontsize,
        )
        fig.tight_layout(rect=(0, 0, 1, content_top), h_pad=1.0, w_pad=0.8)
        save(fig, path)

    def make_mrr_grid() -> tuple[plt.Figure, list[plt.Axes]]:
        fig = plt.figure(figsize=(12, 6.8))
        grid = fig.add_gridspec(2, 6)
        axes = [
            fig.add_subplot(grid[0, 0:2]),
            fig.add_subplot(grid[0, 2:4]),
            fig.add_subplot(grid[0, 4:6]),
            fig.add_subplot(grid[1, 1:3]),
            fig.add_subplot(grid[1, 3:5]),
        ]
        return fig, axes

    recall_train_widths = [5.5, 6.5, 7.5, 8.5]
    for group, metrics in metric_groups.items():
        train_widths = (
            recall_train_widths if group == "recall" else JINA_TRAIN_WIDTHS
        )
        if group == "mrr":
            fig, axes = make_mrr_grid()
            metric = metrics[0]
            for panel_index, (ax, train) in enumerate(zip(axes, train_widths)):
                for label in FIGURE_3_FAMILIES:
                    ax.plot(
                        tests,
                        [
                            float(model_data[label][train][test][metric])
                            for test in tests
                        ],
                        color=model_colors[label],
                        marker="o" if label == "GTE ModernColBERT v1" else "x",
                        linewidth=(
                            MULTI_VECTOR_LINEWIDTH
                            if label == "GTE ModernColBERT v1"
                            else SINGLE_VECTOR_LINEWIDTH
                        ),
                        label=label,
                    )
                ax.set_title(f"Training Width {train:g}", fontsize=11)
                if panel_index in (0, 3):
                    ax.set_ylabel("MRR", fontsize=label_fontsize)
                if panel_index >= 3:
                    ax.set_xlabel("Test Width", fontsize=label_fontsize)
                ax.set_xticks(tests)
                ax.tick_params(axis="both", labelsize=tick_fontsize)
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_locator(LinearLocator(4))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.grid(True, alpha=0.3)
            finish_grid(
                fig,
                axes[0],
                3,
                PLOTS / "appendix" / "finetuned-width-sweeps-mrr.pdf",
                content_top=0.95,
            )
            continue

        columns = len(metrics)
        fig, axes = plt.subplots(
            len(train_widths),
            columns,
            figsize=(12 if columns == 3 else 6, 2.05 * len(train_widths) + 0.6),
            sharex=True,
            squeeze=False,
        )
        for row_index, train in enumerate(train_widths):
            for column_index, metric in enumerate(metrics):
                ax = axes[row_index, column_index]
                for label in FIGURE_3_FAMILIES:
                    values = [
                        float(model_data[label][train][test][metric])
                        for test in tests
                    ]
                    ax.plot(
                        tests,
                        values,
                        color=model_colors[label],
                        marker="o" if label == "GTE ModernColBERT v1" else "x",
                        linewidth=(
                            MULTI_VECTOR_LINEWIDTH
                            if label == "GTE ModernColBERT v1"
                            else SINGLE_VECTOR_LINEWIDTH
                        ),
                        label=label,
                    )
                if row_index == 0:
                    ax.set_title(metric_axis_label(metric), fontsize=11)
                if column_index == 0:
                    ax.set_ylabel(f"Train {train:g}\nScore", fontsize=label_fontsize)
                if row_index == len(train_widths) - 1:
                    ax.set_xlabel("Test Width", fontsize=label_fontsize)
                ax.set_xticks(tests)
                ax.tick_params(axis="both", labelsize=tick_fontsize)
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_locator(LinearLocator(4))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.grid(True, alpha=0.3)
        finish_grid(
            fig,
            axes[0, 0],
            3,
            PLOTS / "appendix" / f"finetuned-width-sweeps-{group}.pdf",
        )

    joint, zero_shot = load_jina_joint_results()
    separate = load_jina_separate_results()
    jina_styles = {
        "MV": ("tab:red", "o", MULTI_VECTOR_LINEWIDTH),
        "SV": ("tab:blue", "x", SINGLE_VECTOR_LINEWIDTH),
    }

    def plot_jina_grid(
        fine_tuned: dict[str, dict[float, dict[float, dict[str, str]]]],
        recall_train_widths: list[float],
        prefix: str,
    ) -> None:
        for group, metrics in metric_groups.items():
            train_widths = (
                recall_train_widths if group == "recall" else JINA_TRAIN_WIDTHS
            )
            if group == "mrr":
                fig, axes = make_mrr_grid()
                metric = metrics[0]
                for panel_index, (ax, train) in enumerate(
                    zip(axes, train_widths)
                ):
                    for mode in ("MV", "SV"):
                        color, marker, linewidth = jina_styles[mode]
                        ax.plot(
                            tests,
                            [
                                float(fine_tuned[mode][train][test][metric])
                                for test in tests
                            ],
                            color=color,
                            marker=marker,
                            linewidth=linewidth,
                            label=f"{mode} fine-tuned",
                        )
                        ax.plot(
                            tests,
                            [
                                float(zero_shot[mode][test][metric])
                                for test in tests
                            ],
                            color=color,
                            marker=marker,
                            linestyle=":",
                            linewidth=linewidth,
                            label=f"{mode} zero-shot",
                        )
                    ax.set_title(f"Training Width {train:g}", fontsize=11)
                    if panel_index in (0, 3):
                        ax.set_ylabel("MRR", fontsize=label_fontsize)
                    if panel_index >= 3:
                        ax.set_xlabel("Test Width", fontsize=label_fontsize)
                    ax.set_xticks(tests)
                    ax.tick_params(axis="both", labelsize=tick_fontsize)
                    ax.set_ylim(bottom=0)
                    ax.yaxis.set_major_locator(LinearLocator(4))
                    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                    ax.grid(True, alpha=0.3)
                finish_grid(
                    fig,
                    axes[0],
                    4,
                    PLOTS / "appendix" / f"{prefix}-mrr.pdf",
                    content_top=0.95,
                )
                continue

            columns = len(metrics)
            fig, axes = plt.subplots(
                len(train_widths),
                columns,
                figsize=(
                    12 if columns == 3 else 6,
                    2.05 * len(train_widths) + 0.6,
                ),
                sharex=True,
                squeeze=False,
            )
            for row_index, train in enumerate(train_widths):
                for column_index, metric in enumerate(metrics):
                    ax = axes[row_index, column_index]
                    for mode in ("MV", "SV"):
                        color, marker, linewidth = jina_styles[mode]
                        ax.plot(
                            tests,
                            [
                                float(fine_tuned[mode][train][test][metric])
                                for test in tests
                            ],
                            color=color,
                            marker=marker,
                            linewidth=linewidth,
                            label=f"{mode} fine-tuned",
                        )
                        ax.plot(
                            tests,
                            [
                                float(zero_shot[mode][test][metric])
                                for test in tests
                            ],
                            color=color,
                            marker=marker,
                            linestyle=":",
                            linewidth=linewidth,
                            label=f"{mode} zero-shot",
                        )
                    if row_index == 0:
                        ax.set_title(metric_axis_label(metric), fontsize=11)
                    if column_index == 0:
                        ax.set_ylabel(
                            f"Train {train:g}\nScore", fontsize=label_fontsize
                        )
                    if row_index == len(train_widths) - 1:
                        ax.set_xlabel("Test Width", fontsize=label_fontsize)
                    ax.set_xticks(tests)
                    ax.tick_params(axis="both", labelsize=tick_fontsize)
                    ax.set_ylim(bottom=0)
                    ax.yaxis.set_major_locator(LinearLocator(4))
                    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                    ax.grid(True, alpha=0.3)
            finish_grid(
                fig,
                axes[0, 0],
                4,
                PLOTS / "appendix" / f"{prefix}-{group}.pdf",
            )

    plot_jina_grid(
        joint,
        [6.5, 7.5, 8.5, 9.5],
        "jina-joint-width-sweeps",
    )
    plot_jina_grid(
        separate,
        JINA_TRAIN_WIDTHS,
        "jina-separate-width-sweeps",
    )
    return 9


def plot_fine_tuning() -> int:
    tables = parse_tables(REPORTS / "finetuned-hardneg.md")
    # family -> step -> train width -> test width -> row
    data: dict[str, dict[int, dict[float, dict[float, dict[str, str]]]]] = {}
    for context, header, rows in tables:
        if "All artifacts" not in context or "Train" not in header:
            continue
        family = context[-1]
        if family not in FINETUNE_FAMILIES:
            continue
        for row in rows:
            if row.get("Grid") != "canonical":
                continue
            step = int(row["Step"])
            train = width_value(row["Train"])
            test = width_value(row["Test"])
            data.setdefault(family, {}).setdefault(step, {}).setdefault(train, {})[test] = row

    written = 0
    for family, (slug, title) in FINETUNE_FAMILIES.items():
        by_step = data[family]
        final_step = max(by_step)
        steps = sorted(by_step)
        trains = sorted(by_step[final_step])
        tests = sorted(by_step[final_step][trains[0]])
        root = PLOTS / "fine-tuning" / slug

        for metric in ALL_METRICS:
            group = METRIC_GROUP[metric]
            stem = metric.replace("@", "_at_")

            fig, ax = plt.subplots(figsize=(7.5, 5))
            colors = plt.cm.viridis([i / max(len(tests) - 1, 1) for i in range(len(tests))])
            for color, test in zip(colors, tests):
                ax.plot(
                    trains,
                    [float(by_step[final_step][t][test][metric]) for t in trains],
                    marker="o",
                    color=color,
                    label=f"{test}",
                )
            ax.set_xlabel("train width (mean tokens per chunk)")
            ax.set_ylabel(metric_axis_label(metric))
            ax.set_title(f"{metric_axis_label(metric)} vs train width - step {final_step}\n{title}")
            ax.set_xticks(trains)
            ax.grid(True, alpha=0.3)
            ax.legend(title="test width", fontsize=8, ncol=2)
            save(fig, root / "final-checkpoint" / group / f"{stem}.png")
            written += 1

            fig, ax = plt.subplots(figsize=(7.5, 5))
            colors = plt.cm.plasma([i / max(len(steps) - 1, 1) for i in range(len(steps))])
            for color, step in zip(colors, steps):
                means = [
                    sum(float(by_step[step][t][test][metric]) for test in tests) / len(tests)
                    for t in trains
                ]
                ax.plot(trains, means, marker="o", color=color, label=f"{step}")
            ax.set_xlabel("train width (mean tokens per chunk)")
            ax.set_ylabel(f"{metric_axis_label(metric)} (mean over test widths)")
            ax.set_title(
                f"{metric_axis_label(metric)} vs train width by checkpoint\n{title}"
            )
            ax.set_xticks(trains)
            ax.grid(True, alpha=0.3)
            ax.legend(title="step", fontsize=8, ncol=2)
            save(fig, root / "checkpoint-trajectory" / group / f"{stem}.png")
            written += 1
    return written


def write_readme(
    zero_shot_count: int,
    figure_1_count: int,
    figure_2_count: int,
    figure_3_count: int,
    figure_4_count: int,
    figure_5_count: int,
    appendix_count: int,
    fine_tune_count: int,
) -> None:
    lines = [
        "# Width-sweep Plots",
        "",
        "Generated by `eval/plot_width_sweep_reports.py` from the markdown tables in",
        "`results/reports`. Re-run with `python eval/plot_width_sweep_reports.py`.",
        "",
        "## `zero-shot/`",
        "",
        f"One plot per metric ({zero_shot_count} total). Zero-shot models have no",
        "training width, so the x-axis is the test width and each line is one model.",
        "Plots are split into `recall/`, `ndcg/`, and `other/` subfolders. Source",
        "table: `reports/zero-shot-width-sweep.md`.",
        "",
        "## `figure-1/jina-v4-joint/`",
        "",
        f"{figure_1_count} plots compare the jointly trained Jina SV and MV heads",
        "at checkpoint 6250 with their zero-shot baselines. Each training width has",
        "a three-panel Recall@2/10/100 figure in autoscaled and fixed 0-to-1 forms.",
        "MV is red, SV is blue, fine-tuned curves are solid, and zero-shot curves",
        "are dotted.",
        "",
        "## `figure-2/zero-shot/`",
        "",
        f"{figure_2_count} autoscaled three-panel plot compares Qwen3 Embedding",
        "0.6B, Snowflake Arctic Embed L v2, Cohere Embed v4, OpenAI Text",
        "Embedding 3 Large, and GTE ModernColBERT v1 on Recall@2/10/100.",
        "ModernColBERT is the double solid multi-vector curve; Jina is excluded.",
        "",
        "## `figure-3/fine-tuned/`",
        "",
        f"{figure_3_count} autoscaled three-panel plots compare the fine-tuned Qwen3",
        "Embedding 0.6B, Snowflake Arctic Embed L v2, and GTE ModernColBERT v1",
        "models on Recall@2/10/100, one plot per training width.",
        "",
        "## `appendix/training-width-sweep-all-tests.pdf`",
        "",
        f"{figure_4_count} nine-panel plot compares Recall@100 over training width",
        "for the three fine-tuned open-source models at every test width.",
        "",
        "## `figure-5/jina-v4-joint/`",
        "",
        f"{figure_5_count} two-panel stacked-bar plots compare Recall and nDCG for",
        "the jointly trained Jina SV and MV heads at test width 3.5, one plot per",
        "training width. The lighter lower segment is the zero-shot baseline and",
        "the darker upper segment is the improvement from fine-tuning at checkpoint",
        "6250.",
        "",
        "## `appendix/`",
        "",
        f"{appendix_count} compact composite figures contain the remaining",
        "fine-tuned model widths, the remaining jointly trained Jina widths, and",
        "all separately trained Jina widths. Each family has Recall@2/10/100,",
        "nDCG@2/10/100, and MRR figures.",
        "",
        "## `fine-tuning/`",
        "",
        f"{fine_tune_count} plots across five training families, sourced from the",
        "canonical rows of `reports/finetuned-hardneg.md`. ColBERT uses the",
        "one-positive objective and Jina uses the joint runs. The separate Jina",
        "SV and corrected MV families are reported separately and are excluded",
        "from this detailed plot tree.",
        "",
        "| Folder | Family | Objective |",
        "| --- | --- | --- |",
    ]
    for family, (slug, title) in FINETUNE_FAMILIES.items():
        objective = title.split(" - ", 1)[1]
        lines.append(f"| `{slug}` | {family} | {objective} |")
    lines += [
        "",
        "Each family contains:",
        "",
        "- `final-checkpoint/` - x = train width, y = metric at the latest complete",
        "  checkpoint (step 6250), one line per test width.",
        "- `checkpoint-trajectory/` - x = train width, y = metric averaged over the",
        "  nine test widths, one line per checkpoint step.",
        "",
        "Both are split into `recall/`, `ndcg/`, and `other/` subfolders covering",
        "Recall@1/2/5/10/50/100, nDCG@1/2/5/10/50/100, MRR, and average first",
        "relevant rank.",
        "",
    ]
    (PLOTS / "README.md").write_text("\n".join(lines))


def main() -> None:
    zero_shot_count = plot_zero_shot()
    figure_1_count = plot_figure_1()
    figure_2_count = plot_figure_2()
    figure_3_count = plot_figure_3()
    figure_4_count = plot_figure_4()
    figure_5_count = plot_figure_5_split()
    appendix_count = plot_appendix_width_sweeps()
    fine_tune_count = plot_fine_tuning()
    write_readme(
        zero_shot_count,
        figure_1_count,
        figure_2_count,
        figure_3_count,
        figure_4_count,
        figure_5_count,
        appendix_count,
        fine_tune_count,
    )
    print(f"zero-shot plots: {zero_shot_count}")
    print(f"figure 1 plots: {figure_1_count}")
    print(f"figure 2 plots: {figure_2_count}")
    print(f"figure 3 plots: {figure_3_count}")
    print(f"figure 4 plots: {figure_4_count}")
    print(f"figure 5 plots: {figure_5_count}")
    print(f"appendix plots: {appendix_count}")
    print(f"fine-tuning plots: {fine_tune_count}")


if __name__ == "__main__":
    main()
