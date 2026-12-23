"""2D simplex plots from ir_dynamics_with_AAs.nb."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize


# Transform the points and gradients to the coordinates of the triangle.
d = np.deg2rad(60)
transformMatrix = np.array([[np.cos(-2 * d), np.sin(-2 * d)],
                            [np.cos(-d), np.sin(-d)]])

# Color stops from the BarLegend rasters stored in the notebook.
RedBlueTones = [
    (0.450385, 0.157961, 0.217975),
    (0.599449, 0.262748, 0.294618),
    (0.721701, 0.434448, 0.400225),
    (0.813151, 0.617722, 0.507726),
    (0.865768, 0.767491, 0.623596),
    (0.857126, 0.848339, 0.734867),
    (0.771923, 0.848195, 0.811697),
    (0.619710, 0.781131, 0.831119),
    (0.433786, 0.670834, 0.793785),
    (0.256859, 0.523007, 0.711644),
    (0.139681, 0.311666, 0.550652),
]
GrayTonesReverse = [
    (0.917794, 0.920966, 0.881936),
    (0.753644, 0.757794, 0.737969),
    (0.515930, 0.541278, 0.547958),
    (0.333565, 0.367922, 0.391532),
    (0.225356, 0.246889, 0.268731),
    (0.100000, 0.100000, 0.100000),
]
customRepColor = [GrayTonesReverse[0], (0.1, 0.2, 0.0)]


def vectorField(allTransformedPoints, transformedGradients):
    # Reproduce ListVectorPlot's automatic scaling from the saved ArrowBox
    # coordinates. Lengths use the square root of the magnitude and span
    # a factor of three in coordinates normalized to the sampled triangle.
    magnitude = np.linalg.norm(transformedGradients, axis=1)
    scaled = Normalize()(np.sqrt(magnitude))
    headSize = np.sqrt(0.2835 / len(magnitude)) * (1 + 2 * scaled) / 3
    span = np.ptp(allTransformedPoints, axis=0)
    length = np.linalg.norm(transformedGradients / span, axis=1)
    scale = np.divide(2 * headSize, length, out=np.zeros_like(length), where=length != 0)
    return transformedGradients * scale[:, None]


def simplexPlot(title, legend, values, colors, popsize, popSizeForPlot,
                allTransformedPoints, allinvalidTransformedPoints, vectors):
    # ImageSize -> 550, LegendMarkerSize -> 450, in printer's points.
    fig = plt.figure(figsize=(720 / 72, 550 / 72))
    ax = fig.add_axes([70 / 720, 33 / 550, 500 / 720, 440 / 550])
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-0.52 * popsize, 0.52 * popsize)
    ax.set_ylim(-0.89 * popsize, 0.025 * popsize)
    fig.text(320 / 720, 0.99, title, fontsize=20, weight="bold", ha="center", va="top")

    vertices = np.vstack(([0, 0], popsize * transformMatrix))
    ax.fill(*vertices.T, color="0.9", linewidth=0)

    pointScale = 0.0025 * 3 / np.sqrt(popSizeForPlot)
    pointSize = 500 * popSizeForPlot * pointScale
    cmap = LinearSegmentedColormap.from_list(legend, colors, N=10001)
    points = ax.scatter(*allTransformedPoints.T, s=pointSize ** 2, c=values,
                        cmap=cmap, vmin=0, vmax=1, linewidths=0)
    ax.quiver(*allTransformedPoints.T, *vectors.T, color="black", pivot="middle",
              angles="xy", scale_units="xy", scale=1, units="dots", width=fig.dpi / 72,
              headwidth=5, headlength=8, headaxislength=6, minshaft=2)

    if len(allinvalidTransformedPoints):
        ax.scatter(*allinvalidTransformedPoints.T, s=pointSize ** 2, color="0.5", linewidths=0)
        ax.scatter(*allinvalidTransformedPoints.T, s=(0.9 * pointSize) ** 2, color=str(2 / 3), linewidths=0)

    labelFontSize = 24
    ax.text(0, 2.5, "Disc", ha="center", va="bottom", weight="bold", fontsize=labelFontSize)
    for name, vertex in zip(("AllC", "AllD"), vertices[1:]):
        ax.annotate(name, vertex * 1.15, xytext=(0, 21), textcoords="offset points",
                    annotation_clip=False, ha="center", va="bottom", weight="bold", fontsize=labelFontSize)

    cax = fig.add_axes([635 / 720, 50 / 550, 22 / 720, 450 / 550])
    bar = fig.colorbar(points, cax=cax, ticks=np.linspace(0, 1, 6))
    bar.set_label(legend, fontsize=16, labelpad=8)
    bar.ax.yaxis.set_label_position("left")
    bar.ax.tick_params(labelsize=16)
    return fig


def plotSimplexes(folder, simplexFileName, popsize, popSizeForPlot, possibleAAstates,
                  notpossibleAAstates, gradients, reputations, cooperation, stationary):
    allTransformedPoints = np.asarray(possibleAAstates) @ transformMatrix
    allinvalidTransformedPoints = np.asarray(notpossibleAAstates).reshape(-1, 2) @ transformMatrix
    transformedGradients = gradients @ transformMatrix
    vectors = vectorField(allTransformedPoints, transformedGradients)
    args = popsize, popSizeForPlot, allTransformedPoints, allinvalidTransformedPoints, vectors

    repPlot = simplexPlot("Average Reputation", "Average Reputation", reputations, RedBlueTones, *args)
    coopPlot = simplexPlot("Average Cooperation", "Average Cooperation", cooperation, customRepColor, *args)
    normalizedStationary = Normalize()(stationary)
    distPlot = simplexPlot("Stationary Distribution", "Stationary Distribution (Rescaled)",
                           normalizedStationary, GrayTonesReverse, *args)

    for plot, suffix in [(repPlot, "rep"), (coopPlot, "coop"), (distPlot, "dist")]:
        plot.savefig(Path(folder) / (simplexFileName + suffix + ".pdf"))
        plt.close(plot)
