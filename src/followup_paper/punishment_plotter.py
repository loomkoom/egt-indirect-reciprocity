import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

import punishment_strategy as strategy
import punishment_utils as utils
from punishment_strategy import get_states_strat, grad_disc_alld

line_colors = [(0.3686, 0.5059, 0.7098), (0.9216, 0.3843, 0.2078), (0.5608, 0.6902, 0.1961), (0.8784, 0.6118, 0.1412), (0.5, 0.5, 0.5), (0.2333, 0.2333, 0.2333)]
markerTypes = ["o", "s", "D", "P", "^", "X", "|"]
letter_labels = ["a)", "b)", "c)", "d)", "e)", "f)", "g)", "h)", "i)", "j)", "k)", "l)"]

# matplotlib doesn't have the :matter colormap of the julia code
matter = LinearSegmentedColormap.from_list("matter", np.array([
    (253, 237, 176), (250, 205, 145), (246, 173, 119), (240, 142, 98), (231, 109, 84), (216, 80, 83),
    (195, 56, 90), (168, 40, 96), (138, 29, 99), (107, 24, 93), (76, 21, 80), (47, 15, 61)]) / 255)


# --------------------------
# Utility functions
# --------------------------

def get_index_k(lis: list, k: int) -> list:  # aux function to do cross dimensional array indexing
    return [res[k] for res in lis]


def transform_points(points: np.ndarray) -> np.ndarray:
    # transforms points to the new triangle coordinates
    d = np.pi / 3
    tmatrix = np.array([[np.cos(-2 * d), np.sin(-2 * d)], [np.cos(-d), np.sin(-d)]])
    return points @ tmatrix


def closest_index(sample_states: np.ndarray, point: np.ndarray) -> int:
    distances = np.sqrt((point[0] - sample_states[:, 0]) ** 2 + (point[1] - sample_states[:, 1]) ** 2)
    return np.argmin(distances)


def extract_data_sample(all_stts: np.ndarray, data: np.ndarray, sample_stts: np.ndarray) -> np.ndarray:
    # works for both vectors and matrices, so extract_data_vector_sample of the julia code isn't needed
    dataSample = np.zeros((len(sample_stts), *data.shape[1:]))
    # iterate over each point in sample_stts and find its corresponding data value
    for i, point in enumerate(sample_stts):
        # find the index of the point in all_stts
        index_in_all_stts = np.flatnonzero((all_stts == point).all(axis=1))[0]
        # copy the data value from data to dataSample
        dataSample[i] = data[index_in_all_stts]
    return dataSample


def rescale_norm(x: np.ndarray, y: np.ndarray, minNorm: float, maxNorm: float) -> tuple:
    # calculate norms
    norms = np.sqrt(x ** 2 + y ** 2)

    # rescale norms to range [minNorm, maxNorm]
    scaled_norms = (norms - norms.min()) / (norms.max() - norms.min()) * (maxNorm - minNorm) + minNorm

    # rescale vectors, a vector of length 0 becomes nan and isn't drawn
    with np.errstate(invalid="ignore", divide="ignore"):
        return x * (scaled_norms / norms), y * (scaled_norms / norms)


# does what the options of Axis() do in the julia code
def format_axis(ax, title: str, xlabel: str, ylabel: str, xticks, yticks, xlims: tuple, ylims: tuple, yminorticks: bool = True, titlesize: int = 24, labelsize: int = 20, ticklabelsize: int = 16):
    ax.set_title(title, fontsize=titlesize, weight="bold")
    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(ylabel, fontsize=labelsize)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.tick_params(labelsize=ticklabelsize)
    if yminorticks:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlim(xlims)
    ax.set_ylim(ylims)
    ax.grid(color="0.88", linewidth=1)
    ax.set_axisbelow(True)


# limits from the first to the last value, with a small margin on the right (xautolimitmargin in the julia code)
def x_limits(x_values: list) -> tuple:
    return x_values[0], x_values[-1] + 0.01 * (x_values[-1] - x_values[0])


def make_figure(width: int, height: int, nrows: int = 1, ncols: int = 1) -> tuple:
    # axes is always a 2D array
    return plt.subplots(nrows, ncols, figsize=(width / 72, height / 72), facecolor="none", layout="constrained", squeeze=False)


def side_legend(ax, title: str, handles: list = None):
    # legend on the right side of the axis
    if handles is None:
        handles = ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, title=title, title_fontproperties={"weight": "bold", "size": 14}, fontsize=14, loc="center left", bbox_to_anchor=(1.02, 0.5))


def letter_label(ax, letter: str):
    # just above the top left corner of the axis
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-35, 6), textcoords="offset points", weight="bold", fontsize=24)


def save_plot(f, folder: str, name: str):
    f.savefig(os.path.join(folder, name))
    plt.close(f)


# --------------------------
# Plotting functions
# --------------------------

def plot_coop_indexes(results: list, x_axis_scale: list, subplot_titles: list, folder_path: str, filenames: list, labelOfFilenames: str):
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    f, axes = make_figure(1200, 700, 2, 2)

    coop_y_axis = ["Cooperation Index, Iᴴᴴ", "Cooperation Index, Iᴴᴬ", "Cooperation Index, Iᴬᴴ", "Cooperation Index, Iᴴ", "Cooperation Index, Iᴴ"]

    for i in range(4):  # for each type of coop index, we make a plot
        ax = axes.flat[i]
        XAxisTitle = "Interactions with AA, τ" if i == 0 or i == 2 else ""
        format_axis(ax, subplot_titles[i], XAxisTitle, coop_y_axis[i], np.arange(0, 1.01, 0.1), np.arange(0, 1.01, 0.2), x_limits(x_axis_scale), (-0.05, 1.051))

        res = [get_index_k(r, i) for r in results]  # get the appropriate coop index from each result

        for v in range(len(res)):
            # add lines incrementally for each norm
            ax.plot(x_axis_scale, res[v], label=filenames[v], color=line_colors[v], marker=markerTypes[v])

        letter_label(ax, letter_labels[i])

    side_legend(axes[0, 1], labelOfFilenames)

    # save the plot inside the folder
    save_plot(f, plot_path, "coop_index.pdf")


def plot_reputations(results: list, x_axis_scale: list, line_titles: list, folder_path: str, filenames: list):
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    green, red, blue, black = (9 / 255, 150 / 255, 11 / 255), (180 / 255, 50 / 255, 25 / 255), (13 / 255, 140 / 255, 227 / 255), (15 / 255, 15 / 255, 15 / 255)
    rep_line_colors = [green, red, blue, green, red, blue, black]

    f, axes = make_figure(1700, 700, 2, len(results))

    for k in range(len(results) * 2):  # human-assigned reputations in the first row, AA-assigned in the second
        i = k % len(results)
        first_row = k < len(results)

        # define when plot parts appear
        keepLegend = i == len(results) - 1  # legend = name of each line
        XAxisTitle = "Interactions with AA, τ" if i == 0 else ""
        YAxisTitle = ("Human-Assigned Reputation, rᴴ" if first_row else "AA-Assigned Reputation, rᴬ") if i == 0 else ""
        snlab = filenames[i] if first_row else ""

        ax = axes.flat[k]
        format_axis(ax, snlab, XAxisTitle, YAxisTitle, np.arange(0, 1.01, 0.1), np.arange(0, 1.01, 0.2), (-0.05, 1.051), (-0.05, 1.051))

        res = np.array(results[i]).T

        for v in ([0, 1, 2, 6] if first_row else [3, 4, 5]):
            # add lines incrementally for each reputation
            ax.plot(x_axis_scale, res[v], label=line_titles[v], color=rep_line_colors[v], marker=markerTypes[v])

        if keepLegend:
            ax.legend(title="Strategy", title_fontproperties={"weight": "bold", "size": 14}, fontsize=14, loc="center right")

        letter_label(ax, letter_labels[k])

    # save the plot inside the folder
    save_plot(f, plot_path, "reputation.pdf")


def plot_simplex(gradients: list, reputation: list, cooperation: list, stationary: np.ndarray, disagreement: list, popsize: int, sample_size: int, folder_path: str, path_extension: str, file_extension: str):
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots", "Simplex", path_extension)
    os.makedirs(plot_path, exist_ok=True)

    sample_states = np.array(get_states_strat(sample_size))[:, :2]
    sample_states = np.round(sample_states * (popsize / sample_size))

    # calculate sum of stationary distributions for the sample states (necessary since sample states < all_states)
    all_states = np.array(get_states_strat(popsize))[:, :2]
    stationary_sum = np.zeros(len(sample_states))

    for i in range(len(all_states)):
        closest_indx = closest_index(sample_states, all_states[i])
        stationary_sum[closest_indx] += stationary[i]

    # transform points
    all_transformed_points = transform_points(sample_states)
    sample_grads = extract_data_sample(all_states, np.array(gradients)[:, :2], sample_states) * sample_size * 1.3
    transformed_gradients = transform_points(sample_grads)

    # only get reputations and coop for specific points
    sample_rep = extract_data_sample(all_states, np.array(reputation), sample_states)
    sample_coop = extract_data_sample(all_states, np.array(cooperation), sample_states)
    sample_disagreement = extract_data_sample(all_states, np.array(disagreement), sample_states)

    # Plotting

    x_axis_lims, y_axis_lims = (-popsize / 1.5, popsize / 1.5), (-popsize, popsize / 4.9)

    f_rep, ((ax_rep,),) = make_figure(800, 700)
    ax_rep.set_title("Average Reputation, rᴴ", fontsize=24, weight="bold")

    f_coop, ((ax_coop,),) = make_figure(800, 700)
    ax_coop.set_title("Cooperation Index, Iᴴᴴ", fontsize=24, weight="bold")

    f_disagreement, ((ax_disagreement,),) = make_figure(800, 700)
    ax_disagreement.set_title("Average Disagreement, qᵈ", fontsize=24, weight="bold")

    f_statdist, ((ax_statdist,),) = make_figure(800, 700)
    ax_statdist.set_title("Stationary Distribution, σₙ", fontsize=24, weight="bold")

    f_combined, ((ax_combined,),) = make_figure(1050, 700)

    # add indicators for each pop
    labelFontSize = 24
    colorbarTickSize = 20
    # a makie hexagon of size 1 is 0.75 wide
    point_scale = popsize * 0.41 * 0.75

    y_axis_increase = popsize / 10  # pulls points up
    x_points, y_points = all_transformed_points[:, 0], all_transformed_points[:, 1] + y_axis_increase

    def pop_labels(ax, offsets):
        for name, offset in zip(["DISC", "ALLC", "ALLD"], offsets):
            ax.annotate(name, (1, 1), xycoords="axes fraction", xytext=offset, textcoords="offset points", ha="left", va="top", weight="bold", fontsize=labelFontSize, annotation_clip=False)

    def hexagons(ax, x, y, size, **colors):
        return ax.scatter(x, y, marker="h", s=size ** 2, linewidths=0, **colors)

    def colorbar(f, ax, points, label, ticks):
        bar = f.colorbar(points, ax=ax, shrink=2.5 / 4, aspect=28, ticks=ticks)
        bar.ax.tick_params(labelsize=colorbarTickSize)
        bar.set_label(label, fontsize=20)

    def arrows(ax):
        ax.quiver(x_points, y_points, grad_x, grad_y, angles="xy", scale_units="xy", scale=1, units="dots", width=f_rep.dpi / 72, headwidth=7, headlength=7, headaxislength=7, minshaft=1.5)

    for ax in [ax_rep, ax_coop, ax_disagreement, ax_statdist]:
        pop_labels(ax, [(-360, 0), (-644, -530), (-70, -530)])

        # change plot lims and axis decorations
        ax.set_xlim(x_axis_lims)
        ax.set_ylim(y_axis_lims)
        ax.set_axis_off()

        # add black outline
        hexagons(ax, x_points, y_points, point_scale * 1.1, color="black")

    minNorm, maxNorm = 1, 5
    grad_x, grad_y = rescale_norm(transformed_gradients[:, 0], transformed_gradients[:, 1], minNorm, maxNorm)

    rep_color = "RdBu"
    points = hexagons(ax_rep, x_points, y_points, point_scale, c=sample_rep, vmin=0, vmax=1, cmap=rep_color)
    colorbar(f_rep, ax_rep, points, "Average Reputation, rᴴ", np.arange(0, 1.01, 0.1))
    arrows(ax_rep)

    coop_color = "Purples"
    points = hexagons(ax_coop, x_points, y_points, point_scale, c=sample_coop, vmin=0, vmax=1, cmap=coop_color)
    colorbar(f_coop, ax_coop, points, "Cooperation Index, Iᴴᴴ", np.arange(0, 1.01, 0.1))
    arrows(ax_coop)

    disagreement_color = "RdYlGn_r"
    points = hexagons(ax_disagreement, x_points, y_points, point_scale, c=sample_disagreement, vmin=0, vmax=0.5, cmap=disagreement_color)
    colorbar(f_disagreement, ax_disagreement, points, "Average Disagreement, qᵈ", np.arange(0, 0.51, 0.1))
    arrows(ax_disagreement)

    normalized_stationary = stationary_sum / stationary_sum.max()
    statdist_color = matter
    points = hexagons(ax_statdist, x_points, y_points, point_scale, c=normalized_stationary, vmin=0, vmax=1, cmap=statdist_color)
    colorbar(f_statdist, ax_statdist, points, "Stationary Distribution, σₙ", np.arange(0, 1.01, 0.1))
    arrows(ax_statdist)

    # Combined plot
    # repeat the same stuff for the stat dist but add the reputations in the corner
    combinedpoint_scale = popsize * 0.46 * 0.75
    minipoint_scale = popsize * 0.16 * 0.75

    hexagons(ax_combined, x_points, y_points, combinedpoint_scale * 1.1, color="black")
    points_statdist = hexagons(ax_combined, x_points, y_points, combinedpoint_scale, c=normalized_stationary, vmin=0, vmax=1, cmap=statdist_color)

    x_mini, y_mini = all_transformed_points[:, 0] / 3, all_transformed_points[:, 1] / 3 + popsize / 8
    hexagons(ax_combined, x_mini - popsize / 2.5, y_mini, minipoint_scale * 1.25, color="black")
    points_rep = hexagons(ax_combined, x_mini - popsize / 2.5, y_mini, minipoint_scale, c=sample_rep, vmin=0, vmax=1, cmap=rep_color)

    hexagons(ax_combined, x_mini + popsize / 2.5, y_mini, minipoint_scale * 1.25, color="black")
    points_disagreement = hexagons(ax_combined, x_mini + popsize / 2.5, y_mini, minipoint_scale, c=sample_disagreement, vmin=0, vmax=0.5, cmap=disagreement_color)

    # the last one added is the most left one
    colorbar(f_combined, ax_combined, points_disagreement, "Average Disagreement, qᵈ", np.arange(0, 0.51, 0.1))
    colorbar(f_combined, ax_combined, points_rep, "Average Reputation, rᴴ", np.arange(0, 1.01, 0.1))
    colorbar(f_combined, ax_combined, points_statdist, "Stationary Distribution, σₙ", np.arange(0, 1.01, 0.1))

    arrows(ax_combined)

    pop_labels(ax_combined, [(-383, -8), (-705, -572), (-69, -572)])
    # change plot lims and axis decorations
    ax_combined.set_xlim(x_axis_lims)
    ax_combined.set_ylim(y_axis_lims)
    ax_combined.set_axis_off()

    # save all plots
    save_plot(f_rep, plot_path, "simplex_rep_" + file_extension + ".pdf")
    save_plot(f_coop, plot_path, "simplex_coop_" + file_extension + ".pdf")
    save_plot(f_disagreement, plot_path, "simplex_disagreement_" + file_extension + ".pdf")
    save_plot(f_statdist, plot_path, "simplex_statdist_" + file_extension + ".pdf")
    save_plot(f_combined, plot_path, "_simplex_combined_" + file_extension + ".pdf")


def plot_disagreement(results: list, x_axis_scale: list, folder_path: str, filenames: list, labelOfFilenames: str):
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    f, ((ax,),) = make_figure(600, 350)
    format_axis(ax, "", "Interactions with AA, τ", "Average Disagreement, qᵈ", np.arange(0, 1.01, 0.1), np.arange(0, 0.51, 0.1), x_limits(x_axis_scale), (-0.05, 0.526))

    for v in range(len(results)):
        # add lines incrementally for each norm
        ax.plot(x_axis_scale, results[v], label=filenames[v], color=line_colors[v], marker=markerTypes[v])

    side_legend(ax, labelOfFilenames)

    # save the plot inside the folder
    save_plot(f, plot_path, "disagreement.pdf")


def plot_diff_reps(results: list, x_axis_scale: list, folder_path: str, filenames: list, labelOfFilenames: str, filetag: str):
    # plot difference between ALLC and ALLD rep, or DISC and ALLD rep
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    f, ((ax,),) = make_figure(600, 350)
    format_axis(ax, "", "Interactions with AA, τ", "Reputation Difference", np.arange(0, 1.01, 0.1), np.arange(-5, 6) / 5, x_limits(x_axis_scale), (-1.05, 1.051))

    for v in range(len(results)):
        # add lines incrementally for each norm
        ax.plot(x_axis_scale, results[v], label=filenames[v], color=line_colors[v], marker=markerTypes[v])

    side_legend(ax, labelOfFilenames)

    # save the plot inside the folder
    save_plot(f, plot_path, "reputation_difference_" + filetag + ".pdf")


def plot_grad(AA_strat: int, norms: list, vectorNAAs: list, popsize: int, execError: float, b: float, gossipRounds: int, mutChance: float, imitAAs: bool, folder_path: str, filenames: list):
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    f, axes = make_figure(1800, 350, 1, len(norms))

    maxRes, minRes = -np.inf, np.inf

    rangeAllD = range(popsize + 1)
    rangefAllD = [a / popsize for a in rangeAllD]

    lineFadeFactor = 4.5

    for i in range(len(norms)):
        ax = axes[0, i]
        ylab = "Gradient of Selection AllD -> Disc" if i == 0 else ""

        ax.plot(rangefAllD, [0 for _ in rangeAllD], color="black")

        # create each line and add it to the plot
        for fAAs in vectorNAAs:
            results = [grad_disc_alld(0, nAllD, norms[i], fAAs, AA_strat, popsize, execError, b, gossipRounds, mutChance, imitAAs) for nAllD in rangeAllD]

            maxRes, minRes = max(max(results), maxRes), min(min(results), minRes)

            ax.plot(rangefAllD, results, color=(*line_colors[i], 1 - fAAs * lineFadeFactor), label="A = " + str(fAAs))

            # check for intersections with x-axis
            x_points = []
            for t in range(len(results) - 1):
                if np.sign(results[t]) * np.sign(results[t + 1]) < 0:
                    # interpolate to find the precise intersection point
                    m = (results[t + 1] - results[t]) / (rangefAllD[t + 1] - rangefAllD[t])
                    c = results[t] - m * rangefAllD[t]
                    x_points.append(-c / m)
            ax.scatter(x_points, np.zeros(len(x_points)), color=line_colors[i], edgecolors="black", linewidths=1, zorder=3)

        # the axis label is the one of the julia code, but the x values are the fraction of AllD
        format_axis(ax, filenames[i], "Fraction of Disc", ylab, np.arange(0, 1.01, 0.1), [], x_limits(rangefAllD), (0, 1), titlesize=20, labelsize=16, ticklabelsize=10)

        if i == len(norms) - 1:
            ax.legend(title="Inter. AA", title_fontproperties={"weight": "bold", "size": 14}, fontsize=14, loc="lower right")

        letter_label(ax, letter_labels[i])

    # change the axis limits across all axis
    minRes = float(f"{minRes:.2g}") - 0.02
    maxRes = float(f"{maxRes:.4g}") + 0.02
    minRes -= 0.01 if round(math.fmod(minRes * 100, 10)) % 2 == 1 else 0.0
    maxRes += 0.01 if round(math.fmod(minRes * 100, 10)) % 2 == 1 else 0.0

    for ax in axes[0]:
        ax.set_yticks(np.arange(minRes, maxRes + 1e-9, 0.04))
        ax.set_ylim(minRes, maxRes)

    # save the plot inside the folder
    save_plot(f, plot_path, "grad_sel_alld_disc.pdf")

    strategy.empty_all_caches()


def b_study_plot(folder_path: str, filenames: list, labelOfFilenames: str):
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    res_path = os.path.join(folder_path, "Results", "ResultsBackup")

    b_vals = utils.parse_float64_array(utils.get_parameter_value(folder_path, "Range of Values"))

    results = [utils.deserialize_file(os.path.join(res_path, name + "_results.pkl")) for name in filenames]
    results_coop = [[results[i][k][0][0][0] for k in range(len(b_vals))] for i in range(len(filenames))]

    # create a single plot for each AAsPop
    f, ((ax,),) = make_figure(600, 350)
    format_axis(ax, "", "Benefit-to-cost ratio, b/c", "Cooperation Index, Iᴴᴴ", np.arange(1, max(b_vals) + 0.1, 1), np.arange(0, 1.01, 0.1), x_limits(b_vals), (0, 1), yminorticks=False)

    for i in range(len(results_coop)):
        # add lines incrementally for each norm
        ax.plot(b_vals, results_coop[i], label=filenames[i], color=line_colors[i], marker=markerTypes[i])

    side_legend(ax, labelOfFilenames)

    # save the plot inside the folder
    save_plot(f, plot_path, "b_study.pdf")


def b_study_multiple_plot(folder_path: str, all_filenames: list, labelOfFilenames: str, filetags: list, AA_fracs: list):
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    res_path = os.path.join(folder_path, "Results", "ResultsBackup")

    b_vals = utils.parse_float64_array(utils.get_parameter_value(folder_path, "Range of Values"))

    # create a single plot for all results - cooperation
    f, axes = make_figure(850, 650, 2, 2)

    for t in range(len(all_filenames)):
        filenames = all_filenames[t]
        results = [utils.deserialize_file(os.path.join(res_path, name + "_results.pkl")) for name in filenames]
        results_coop = [[results[i][k][0][0][0] for k in range(len(b_vals))] for i in range(len(filenames))]

        ax = axes.flat[t]
        xlabel = "Benefit-to-cost ratio, b/c" if t == 0 else ""
        ylabel = "Cooperation Index, Iᴴᴴ" if t == 0 or t == 2 else ""
        format_axis(ax, filetags[t], xlabel, ylabel, np.arange(1, max(b_vals) + 0.1, 1), np.arange(0, 1.01, 0.1), x_limits(b_vals), (0, 1), yminorticks=False)

        for i in range(len(results_coop)):
            # add lines incrementally for each fraction of AAs
            ax.plot(b_vals, results_coop[i], color=(*line_colors[t], 1 - (i + 1) / (len(results_coop) * 1.5)), marker=markerTypes[i])

    # the legend is grey, because each norm has its own color
    elements = [Line2D([], [], color=(0.5, 0.5, 0.5, 1 - (i + 1) / (len(AA_fracs) * 1.5)), marker=markerTypes[i], label=str(AA_fracs[i])) for i in range(len(AA_fracs))]
    side_legend(axes[0, 1], labelOfFilenames, elements)

    # save the plot inside the folder
    save_plot(f, plot_path, "b_study_all_cooperation.pdf")

    # create a single plot for all results - disagreement
    f, axes = make_figure(850, 650, 2, 2)

    for t in range(len(all_filenames)):
        filenames = all_filenames[t]
        results = [utils.deserialize_file(os.path.join(res_path, name + "_results.pkl")) for name in filenames]
        results_disagreement = [[results[i][k][4][0][1] for k in range(len(b_vals))] for i in range(len(filenames))]

        ax = axes.flat[t]
        xlabel = "Benefit-to-cost ratio, b/c" if t == 0 else ""
        ylabel = "Average Disagreement, qᵈ" if t == 0 or t == 2 else ""
        format_axis(ax, filetags[t], xlabel, ylabel, np.arange(1, max(b_vals) + 0.1, 1), np.arange(0, 0.51, 0.1), x_limits(b_vals), (-0.02, 0.51), yminorticks=False)

        for i in range(len(results_disagreement)):
            # add lines incrementally for each fraction of AAs
            ax.plot(b_vals, results_disagreement[i], color=(*line_colors[t], 1 - (i + 1) / (len(results_disagreement) * 1.5)), marker=markerTypes[i])

    side_legend(axes[0, 1], labelOfFilenames, elements)

    # save the plot inside the folder
    save_plot(f, plot_path, "b_study_all_disagreement.pdf")


def error_study_plot(folder_path: str, taus_to_test: list, error_values: list, all_filenames: list, filetags: list, labelOfFilenames: str):
    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    res_path = os.path.join(folder_path, "Results", "ResultsBackup")

    # where cooperation and disagreement are in the results
    # the julia code uses index 1 (I^HA) for cooperation too, although the label says I^HH
    indexRes1_values = [0, 4]
    indexRes2 = 1
    ylabel = ["Cooperation Index, Iᴴᴴ", "Disagreement, qᵈ"]
    titletag = ["Cooperation", "Disagreement"]
    finaltag = ["coop", "disagreement"]
    yticks = [np.arange(0, 1.01, 0.2), np.arange(0, 0.51, 0.1)]
    ylims = [(0, 1), (-0.02, 0.52)]
    errortag = ["Execution", "Assessment"]
    xlabel = ["Execution error, eₑ", "Assessment error, eₐ"]

    # create a plot for both execution and assessment error for both cooperation and disagreement

    for t in range(len(all_filenames)):  # each filename is a pair [execFilenames, assessFilenames]

        for iter in range(2):  # 0 for coop, 1 for disagreement
            f, axes = make_figure(1150, 350, 1, 2)

            for e in range(2):  # first do execution error, then assessment error
                filenames = all_filenames[t][e]
                results = [utils.deserialize_file(os.path.join(res_path, name + "_results.pkl")) for name in filenames]
                results_coop = [[results[i][k][indexRes1_values[iter]][0][indexRes2] for k in range(len(error_values))] for i in range(len(filenames))]

                ax = axes[0, e]
                ax.set_xscale("log")
                format_axis(ax, titletag[iter] + " vs " + errortag[e] + " Error", xlabel[e], ylabel[iter] if e == 0 else "", [1e-4, 1e-3, 1e-2, 0.1, 0.5], yticks[iter], (1e-4, 0.5), ylims[iter], yminorticks=False)
                ax.set_xticklabels(["1e-4", "1e-3", "1e-2", "0.1", "0.5"])
                ax.minorticks_off()

                for i in range(len(results_coop)):
                    # add lines incrementally for each tau
                    ax.plot(error_values, results_coop[i], label=str(taus_to_test[i]), color=(*line_colors[t], 1 - (i + 1) / (len(results_coop) * 1.5)), marker=markerTypes[i])

            # make legend
            side_legend(axes[0, 1], labelOfFilenames)

            # add title label with SN tag
            f.suptitle(filetags[t], fontsize=24, weight="bold")

            # save the plot inside the folder
            save_plot(f, plot_path, filetags[t] + "_" + finaltag[iter] + "_error_study.pdf")


def intermediate_norms_plot(folder_path: str, filename: str, title: str, filetag: str, norms: list, simplify: bool = False):
    # make cooperation and disagreement folder
    plot_path = os.path.join(folder_path, "Plots")
    coop_path = os.path.join(plot_path, "Cooperation")
    os.makedirs(coop_path, exist_ok=True)
    disagreement_path = os.path.join(plot_path, "Disagreement")
    os.makedirs(disagreement_path, exist_ok=True)

    res_path = os.path.join(folder_path, "Results", "ResultsBackup")

    results = utils.deserialize_file(os.path.join(res_path, filename + "_results.pkl"))
    x_range = [i / 10 for i in range(11)]

    for type in [1, 2]:  # type 1 = coop, type 2 = disagreement

        res = [results[k][0][0][0] for k in range(len(norms))]
        if type == 2:
            res = [results[k][4][0][1] for k in range(len(norms))]
        # order="F" is the column order of julia, the first index is the x-axis
        results_matrix = np.reshape(res, (len(x_range), len(x_range)), order="F")

        label = "Cooperation Index, Iᴴᴴ" if type == 1 else "Disagreement, qᵈ"
        crange = (0, 1) if type == 1 else (0, 0.5)
        # plot the heatmap
        f, ((ax,),) = make_figure(600, 600)
        ax.set_title(title, fontsize=14, weight="bold")
        ax.set_xlabel("α¹", fontsize=14)
        ax.set_ylabel("α²", fontsize=14)
        ax.tick_params(labelsize=14)
        # pcolormesh has the rows on the y-axis
        heatmap = ax.pcolormesh(x_range, x_range, results_matrix.T, vmin=crange[0], vmax=crange[1], cmap="viridis")
        f.colorbar(heatmap, ax=ax).set_label(label, fontsize=14)

        if not simplify:

            # add value labels on top of each cell
            for i in range(len(x_range)):
                for j in range(len(x_range)):
                    txtcolor = "white" if results_matrix[i, j] < 0.3 / type else "black"
                    ax.text(x_range[i], x_range[j], str(round(float(results_matrix[i, j]), 2)), color=txtcolor, ha="center", va="center", fontsize=6)
            ax.text(0.04, 0.04, "SH", color="white", fontsize=14)
            ax.text(0.945, 0.045, "IS", color="white", fontsize=14)
            ax.text(0.04, 0.945, "SJ", color="white", fontsize=14)
            ax.text(0.94, 0.94, "SS", color="white", fontsize=14)
        else:
            ax.text(0.01, 0.0, "Shunning", color="white", fontsize=22)
            ax.text(0.84, -0.02, "Image\nScore", color="white", fontsize=22)
            ax.text(0.01, 0.96, "Stern-Judging", color="white", fontsize=22)
            ax.text(0.80, 0.92, "Simple\nStanding", color="white", fontsize=22)

        # save the plot inside the folder
        tag = "_coop" if type == 1 else "_disagreement"
        final_path = coop_path if type == 1 else disagreement_path
        save_plot(f, final_path, filetag + tag + ".pdf")


def plot_coop_indexes_public_vs_private(folder_path: str, folder_path_public: str, folder_path_private: str, filenames: list, filename_reputation: str, bc_val: float):
    # function used purely for Figure 2 of the main text, showcasing the difference between public and private reputations
    # requires the folder where the plot is stored (folder_path), the folders of the results for public and private reputations,
    # the filenames associated with each results, the filename whose reputation is shown on the right side, and the bc value to evaluate in the right and plot a line in on the left

    # make plot folder
    plot_path = os.path.join(folder_path, "Plots")
    os.makedirs(plot_path, exist_ok=True)

    res_path_pub = os.path.join(folder_path_public, "Results", "ResultsBackup")
    res_path_priv = os.path.join(folder_path_private, "Results", "ResultsBackup")

    b_vals = utils.parse_float64_array(utils.get_parameter_value(folder_path_public, "Range of Values"))

    results_pub = [utils.deserialize_file(os.path.join(res_path_pub, name + "_results.pkl")) for name in filenames]
    results_priv = [utils.deserialize_file(os.path.join(res_path_priv, name + "_results.pkl")) for name in filenames]

    results_coop_pub = [[results_pub[i][k][0][0][0] for k in range(len(b_vals))] for i in range(len(filenames))]
    results_coop_priv = [[results_priv[i][k][0][0][0] for k in range(len(b_vals))] for i in range(len(filenames))]

    f = plt.figure(figsize=(600 / 72, 350 / 72), facecolor="none", layout="constrained")
    grid = f.add_gridspec(2, 2, width_ratios=[3, 1])

    ax = f.add_subplot(grid[:, 0])
    format_axis(ax, "", "Benefit-to-cost ratio, b/c", "Cooperation Index, Iᴴᴴ", np.arange(1, max(b_vals) + 0.1, 1), np.arange(0, 1.01, 0.1), x_limits(b_vals), (0, 1), yminorticks=False)

    for i in range(len(results_coop_pub)):
        # add lines incrementally for each norm in public reps
        ax.plot(b_vals, results_coop_pub[i], color=(*line_colors[i], 0.4), marker=markerTypes[i])
    for i in range(len(results_coop_priv)):
        # add lines incrementally for each norm in private reps
        ax.plot(b_vals, results_coop_priv[i], label=filenames[i], color=line_colors[i], marker=markerTypes[i])
    ax.axvline(bc_val, color="black", linestyle="--", linewidth=1)
    ax.legend(fontsize=10, loc="lower right")

    # Bar plots with average reputation

    # find index of results closest to b/c=3
    index_of_bc = np.argmin(np.abs(np.array(b_vals) - bc_val))
    index_of_norm = filenames.index(filename_reputation)

    result_rep_pub = results_pub[index_of_norm][index_of_bc][1][0]
    results_rep_priv = results_priv[index_of_norm][index_of_bc][1][0]

    strats = ["ALLC", "ALLD", "DISC"]

    ax = f.add_subplot(grid[0, 1])
    format_axis(ax, filename_reputation + " (Public)", "", "Average Reputation, rᴴ", range(3), np.arange(0, 1.01, 0.5), (-0.5, 2.5), (0, 1), False, titlesize=9, labelsize=11, ticklabelsize=12)
    ax.bar(strats, result_rep_pub[:3], color=line_colors[index_of_norm])

    ax = f.add_subplot(grid[1, 1])
    format_axis(ax, filename_reputation + " (Private)", "", "", range(3), np.arange(0, 1.01, 0.5), (-0.5, 2.5), (0, 1), False, titlesize=9, labelsize=11, ticklabelsize=12)
    ax.bar(strats, results_rep_priv[:3], color=line_colors[index_of_norm])

    # save the plot inside the folder
    save_plot(f, plot_path, "b_study.pdf")


def run_all_plots(folder_path: str, filenames: list, sn_labels: list, labelOfFilenames: str, includeSimplex: bool = True):
    res_path = os.path.join(folder_path, "Results", "ResultsBackup")

    # change what part of the results structure we want to extract
    # for now, a plot with all the coop indexes
    interaction_AA_vals = utils.parse_float64_array(utils.get_parameter_value(folder_path, "Range of Values"))
    pops = int(utils.get_parameter_value(folder_path, "Population Size"))
    n_vals = len(interaction_AA_vals)

    results = [utils.deserialize_file(os.path.join(res_path, name + "_results.pkl")) for name in filenames]

    titles_coop = ["Human-Human", "Human-AA", "AA-Human", "Human", "Collective"]
    results_coop = [[results[i][k][0][0] for k in range(n_vals)] for i in range(len(filenames))]

    titles_rep = ["ALLC", "ALLD", "DISC", "ALLC", "ALLD", "DISC", "AA"]
    results_rep = [[results[i][k][1][0] for k in range(n_vals)] for i in range(len(filenames))]
    results_rep = results_rep[:-2]  # take AG and AB

    results_disagreement = [[results[i][k][4][0][1] for k in range(n_vals)] for i in range(len(filenames))]

    results_rep_diff_allc_H, results_rep_diff_disc_H, results_rep_diff_allc_A, results_rep_diff_disc_A = [], [], [], []
    for rep in results_rep:
        results_rep_diff_allc_H.append([rep[k][0] - rep[k][1] for k in range(n_vals)])  # allC-allD - Humans
        results_rep_diff_disc_H.append([rep[k][2] - rep[k][1] for k in range(n_vals)])  # disc-allD
        results_rep_diff_allc_A.append([rep[k][3] - rep[k][4] for k in range(n_vals)])  # allC-allD - AA
        results_rep_diff_disc_A.append([rep[k][5] - rep[k][4] for k in range(n_vals)])  # disc-allD

    plot_coop_indexes(results_coop, interaction_AA_vals, titles_coop, folder_path, sn_labels, labelOfFilenames)
    plot_reputations(results_rep, interaction_AA_vals, titles_rep, folder_path, sn_labels)
    plot_disagreement(results_disagreement, interaction_AA_vals, folder_path, sn_labels, labelOfFilenames)
    plot_diff_reps(results_rep_diff_allc_H, interaction_AA_vals, folder_path, sn_labels, labelOfFilenames, "allc_H")
    plot_diff_reps(results_rep_diff_disc_H, interaction_AA_vals, folder_path, sn_labels, labelOfFilenames, "disc_H")
    plot_diff_reps(results_rep_diff_allc_A, interaction_AA_vals, folder_path, sn_labels, labelOfFilenames, "allc_A")
    plot_diff_reps(results_rep_diff_disc_A, interaction_AA_vals, folder_path, sn_labels, labelOfFilenames, "disc_A")

    # make simplexes with all the social norms, for a given number of AAs
    sample_size = 20  # how many points to include in each simplex side
    if includeSimplex:
        for interVal in [i / 10 for i in range(11)]:
            interAA_index = interaction_AA_vals.index(interVal)

            for i in range(len(sn_labels)):
                gradients_i = results[i][interAA_index][5]
                reputation_i = utils.get_average_rep_states(results[i][interAA_index], pops)
                cooperation_i = get_index_k(results[i][interAA_index][0][1], 0)
                stationary_i = results[i][interAA_index][2]
                disagreement_i = get_index_k(results[i][interAA_index][4][1], 1)
                plot_simplex(gradients_i, reputation_i, cooperation_i, stationary_i, disagreement_i, pops, sample_size, folder_path, "AAs" + str(interVal), sn_labels[i] + "_" + str(interVal))
