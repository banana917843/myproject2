"""Task 1-4 的绘图函数。只负责画图，模型训练都在 main.py 里。"""
import numpy as np
import matplotlib.cm as cm
import matplotlib.colors as mcolors


# 0=setosa, 1=versicolor, 2=virginica，四个任务统一用这套颜色
CLASS_COLORS = ["#1b9e77", "#d95f02", "#7570b3"]
CLASS_MARKERS = ["o", "^", "s"]


def plot_regions(ax, xx, yy, region, X, y):
    # 背景是预测类别，点按真实类别上色，颜色对不上的地方就是分错的
    cmap = mcolors.ListedColormap(CLASS_COLORS)
    bounds = np.arange(-0.5, len(CLASS_COLORS) + 0.5, 1)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    ax.contourf(xx, yy, region, levels=bounds, cmap=cmap, norm=norm, alpha=0.35)

    for c in np.unique(y):
        m = y == c
        ax.scatter(X[m, 0], X[m, 1], c=CLASS_COLORS[c], marker=CLASS_MARKERS[c],
                   edgecolor="black", linewidth=0.6, s=55,
                   label=f"class {c}", zorder=3)

    ax.set_xlabel("x₃ · petal length (cm)")
    ax.set_ylabel("x₄ · petal width (cm)")
    ax.set_title("Predicted regions vs. measured flowers")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # 三个面板共用一个 0-1 色标，不然颜色没法互相比较
    levels = np.linspace(0.0, 1.0, 21)
    for k, ax in enumerate(axes):
        cf = ax.contourf(xx, yy, probabilities[:, :, k], levels=levels,
                         cmap="viridis", vmin=0.0, vmax=1.0)
        cbar = ax.figure.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f"P({class_names[k]})")
        cbar.set_ticks([0.0, 0.5, 1.0])
        ax.set_xlabel("x₃ · petal length (cm)")
        ax.set_ylabel("x₄ · petal width (cm)")
        ax.set_title(f"P({class_names[k]})")


def _probe_grid(X, n=(12, 15, 11)):
    # 在数据范围外面留一点余量，生成三维探针点
    axes = [np.linspace(X[:, i].min() - 0.2, X[:, i].max() + 0.2, n[i]) for i in range(3)]
    g = np.meshgrid(*axes, indexing="ij")
    return g, np.c_[g[0].ravel(), g[1].ravel(), g[2].ravel()]


def plot_boundary_3d(ax, model, X, y):
    # 这个二分类模型是用原始 cm 拟合的，所以 coef_ 可以直接拿来解平面
    for c in np.unique(y):
        m = y == c
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], c=CLASS_COLORS[c],
                   marker=CLASS_MARKERS[c], edgecolor="black", linewidth=0.4,
                   s=35, label=f"class {c}", depthshade=True)

    w = model.coef_[0]
    b = model.intercept_[0]
    g2, g3 = np.meshgrid(np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 30),
                         np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 30))
    # w0*x2 + w1*x3 + w2*x4 + b = 0  ->  反解 x4
    g4 = -(w[0] * g2 + w[1] * g3 + b) / w[2]
    ax.plot_surface(g2, g3, g4, color="0.6", alpha=0.5, linewidth=0,
                    antialiased=True, zorder=1)

    ax.set_xlabel("x₂ · sepal width (cm)")
    ax.set_ylabel("x₃ · petal length (cm)")
    ax.set_zlabel("x₄ · petal width (cm)")
    ax.set_title("Decision plane, P(virginica)=0.5")
    ax.legend(loc="upper left", fontsize=8)


def plot_probability_3d(ax, model, X, y):
    # classes_ == [1, 2]，所以第 1 列才是 P(virginica)
    (g2, g3, g4), probes = _probe_grid(X)
    q = model.predict_proba(probes)[:, 1]

    sc = ax.scatter(g2.ravel(), g3.ravel(), g4.ravel(), c=q, cmap="plasma",
                    vmin=0.0, vmax=1.0, s=18, alpha=0.5, depthshade=False)
    cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.035, pad=0.10)
    cbar.set_label("P(virginica)")
    cbar.set_ticks([0.0, 0.5, 1.0])

    # 观测点用空心画，不然会被探针盖住
    for c in np.unique(y):
        m = y == c
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], facecolor="none",
                   edgecolor=CLASS_COLORS[c], marker=CLASS_MARKERS[c],
                   linewidth=1.6, s=70, label=f"class {c}")

    ax.set_xlabel("x₂ · sepal width (cm)")
    ax.set_ylabel("x₃ · petal length (cm)")
    ax.set_zlabel("x₄ · petal width (cm)")
    ax.set_title("P(virginica) on a 3D probe grid")
    ax.legend(loc="upper left", fontsize=8)


def plot_combined_3d(ax, model, X, y):
    # 扩展：把概率探针和 q=0.5 平面画在一起，能看出哪些位置最不确定
    (g2, g3, g4), probes = _probe_grid(X)
    q = model.predict_proba(probes)[:, 1]

    sc = ax.scatter(g2.ravel(), g3.ravel(), g4.ravel(), c=q, cmap="plasma",
                    vmin=0.0, vmax=1.0, s=16, alpha=0.45, depthshade=False)
    cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.035, pad=0.10)
    cbar.set_label("P(virginica)")
    cbar.set_ticks([0.0, 0.5, 1.0])

    w = model.coef_[0]
    b = model.intercept_[0]
    p2, p3 = np.meshgrid(np.linspace(g2.min(), g2.max(), 20),
                         np.linspace(g3.min(), g3.max(), 20))
    p4 = -(w[0] * p2 + w[1] * p3 + b) / w[2]
    ax.plot_surface(p2, p3, p4, color="0.5", alpha=0.35, linewidth=0)

    for c in np.unique(y):
        m = y == c
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], facecolor="none",
                   edgecolor=CLASS_COLORS[c], marker=CLASS_MARKERS[c],
                   linewidth=1.6, s=70, label=f"class {c}")

    ax.set_xlabel("x₂ · sepal width (cm)")
    ax.set_ylabel("x₃ · petal length (cm)")
    ax.set_zlabel("x₄ · petal width (cm)")
    ax.set_title("Extension: probability probes + q=0.5 plane")
    ax.legend(loc="upper left", fontsize=8)


def draw_frame(ax, state, grid, shape, X, y):
    # 任务 4 的可选部分，没给 learning_states.npz 就先不实现
    raise NotImplementedError
