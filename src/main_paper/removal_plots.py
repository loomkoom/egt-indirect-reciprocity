import csv
import os

import matplotlib.pyplot as plt

folder = os.path.join("Plots", "removal_study")

# colors and markers for the norms from other plots
norm_styles = {
    "Image Score": ((0.3686, 0.5059, 0.7098), "o"),
    "Simple-Standing": ((0.8784, 0.6118, 0.1412), "s"),
    "Shunning": ((0.5608, 0.6902, 0.1961), "v"),
    "Stern-Judging": ((0.9216, 0.3843, 0.2078), "^"),
}

# different palette for the number of AAs and the strategies
AA_styles = {"2": ("#B3B3B3", "o"), "4": ("#555555", "s"), "8": ("black", "^")}
strategy_styles = {"AllC": ("tab:cyan", "o"), "AllD": ("tab:brown", "s"), "Disc": ("tab:purple", "^")}

plt.rcParams["font.family"] = "Arial"


def read_csv(filename):
    with open(os.path.join(folder, filename), newline="") as file:
        return list(csv.DictReader(file))


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(folder, filename), dpi=300)
    plt.close(fig)


def setup_axis(ax):
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.3)


def setup_time_axis(ax):
    setup_axis(ax)
    ax.set_xlim(0, 500)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_xlabel("Generations", fontsize=20)
    ax.axvline(100, color="gray", linestyle="--", linewidth=2)
    ax.text(105, 0.95, "8 AAs leave", fontsize=10)


def plot_cooperation(generations):
    fig, ax = plt.subplots(figsize=(8, 5))
    setup_time_axis(ax)
    for norm, (color, marker) in norm_styles.items():
        # Generation 100 has two rows, just before and just after the AAs leave
        rows = [row for row in generations if row["norm"] == norm]
        x = [int(row["generation"]) for row in rows]
        y = [float(row["coop_humans"]) for row in rows]
        ax.plot(x, y, label=norm, color=color, linewidth=2, marker=marker, markevery=25, markersize=6, markeredgewidth=0)
    ax.set_ylabel("Human cooperation", fontsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=10)
    save_plot(fig, "cooperation.png")


def plot_stay_time(results, baselines):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("400 generations after the AAs leave", fontsize=20)
    for ax, norm in zip(axes, ["Stern-Judging", "Simple-Standing"]):
        setup_axis(ax)
        for nAAs, (color, marker) in AA_styles.items():
            rows = [row for row in results
                    if row["norm"] == norm and row["nAAs"] == nAAs and row["moment"] == "+400"]
            stays = [int(row["stay"]) for row in rows]
            shares = [float(row["share_cooperating"]) for row in rows]
            ax.plot(stays, shares, label=nAAs + " AAs", color=color, linewidth=2,
                    marker=marker, markersize=6, markeredgewidth=0, clip_on=False)
        for row in baselines:
            if row["norm"] == norm and row["nHumans"] == "92":
                ax.axhline(float(row["share_cooperating"]), label="No AAs", color="#B22255",
                           linestyle="--", linewidth=2, clip_on=False, zorder=3)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(stays, stays)
        ax.set_title(norm, fontsize=20)
        ax.set_xlabel("Generations the AAs stay", fontsize=20)
    axes[0].set_ylabel("Share of populations where\nhumans mostly cooperate", fontsize=20)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=10)
    save_plot(fig, "stay_time.png")


def plot_strategies(generations):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, norm in zip(axes, ["Stern-Judging", "Simple-Standing"]):
        setup_time_axis(ax)
        rows = [row for row in generations if row["norm"] == norm]
        x = [int(row["generation"]) for row in rows]
        for strategy, (color, marker) in strategy_styles.items():
            y = [float(row[strategy]) for row in rows]
            ax.plot(x, y, label=strategy, color=color, linewidth=2, marker=marker, markevery=25, markersize=6, markeredgewidth=0)
        ax.set_title(norm, fontsize=20)
    axes[0].set_ylabel("Share of humans", fontsize=20)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=10)
    save_plot(fig, "strategies.png")


if __name__ == "__main__":
    generations = read_csv("generations.csv")
    plot_cooperation(generations)
    plot_stay_time(read_csv("results.csv"), read_csv("baselines.csv"))
    plot_strategies(generations)
