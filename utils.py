import os
from math import ceil
import matplotlib.pyplot as plt

COLORS = ['red', 'blue', 'green', 'orange', 'purple', 'brown']


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")


def load_data():
    import numpy as np
    path = os.path.join(DATA_DIR, "ex7_X.npy")
    return np.load(path).tolist()


def plot_clusters(ax, X, idx, centroids):
    K = len(centroids)
    size, width = (60, 2) if len(X) <= 50 else (15, 1)
    for k in range(K):
        xs = [X[i][0] for i in range(len(X)) if idx[i] == k]
        ys = [X[i][1] for i in range(len(X)) if idx[i] == k]
        ax.scatter(xs, ys, s=size, facecolors='none', edgecolors=COLORS[k % len(COLORS)], linewidths=width, alpha=0.8)
    ax.scatter([c[0] for c in centroids], [c[1] for c in centroids], marker='x', c='k', s=150, linewidths=3)
    ax.grid(True, alpha=0.3)


def plot_result(X, idx, centroids, title):
    _, ax = plt.subplots(figsize=(7, 6))
    plot_clusters(ax, X, idx, centroids)
    ax.set_title(title)
    plt.show()


def _make_grid(n, cols, cell_size=5):
    cols = min(cols, n)
    rows = ceil(n / cols)
    _, axes = plt.subplots(rows, cols, figsize=(cell_size * cols, cell_size * rows),
                             sharex=True, sharey=True, squeeze=False)
    flat = [ax for row in axes for ax in row]
    for ax in flat[n:]:
        ax.axis('off')
    return flat[:n]


def plot_kMeans_progress(X, centroids_history, idx_history, cols=5):
    n = len(idx_history)
    axes = _make_grid(n + 1, cols)
    K = len(centroids_history[0])

    size, width = (60, 2) if len(X) <= 50 else (15, 1)
    axes[0].scatter([x[0] for x in X], [x[1] for x in X], s=size, facecolors='none',
                    edgecolors='gray', linewidths=width, alpha=0.8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Αρχικά δεδομένα")

    for i in range(n):
        ax = axes[i + 1]
        plot_clusters(ax, X, idx_history[i], centroids_history[i])
        for k in range(K):
            path_x = [centroids_history[t][k][0] for t in range(i + 1)]
            path_y = [centroids_history[t][k][1] for t in range(i + 1)]
            ax.plot(path_x, path_y, '-k', linewidth=1)
        ax.set_title(f"Επανάληψη {i + 1}")

    plt.tight_layout()
    plt.show()


def plot_runs(X, runs, cols=3):
    axes = _make_grid(len(runs), cols)

    for r in range(len(runs)):
        centroids, idx, cost = runs[r]
        plot_clusters(axes[r], X, idx, centroids)
        axes[r].set_title(f"Εκτέλεση {r + 1}: κόστος = {cost:.4f}")

    plt.tight_layout()
    plt.show()


def print_kMeans_progress(centroids_history, idx_history):
    for i in range(len(idx_history)):
        print(f"Επανάληψη {i + 1}")
        print("  κέντρα:      ", centroids_history[i])
        print("  idx:         ", idx_history[i])
        print("  νέα κέντρα:  ", centroids_history[i + 1])


def load_image(filename="bird_small.png"):
    img = plt.imread(os.path.join(IMAGES_DIR, filename))
    if img.max() > 1:
        img = img / 255
    return [[list(pixel[:3]) for pixel in row] for row in img.tolist()]


def show_image(img, title=None):
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    if title:
        plt.title(title)
    plt.axis('off')
    plt.show()


def plot_kMeans_RGB(X, centroids):
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter([p[0] * 255 for p in X], [p[1] * 255 for p in X], [p[2] * 255 for p in X],
               c=X, s=0.3, depthshade=False)
    ax.scatter([c[0] * 255 for c in centroids], [c[1] * 255 for c in centroids], [c[2] * 255 for c in centroids],
               c='red', marker='x', s=500, linewidths=3, depthshade=False)
    ax.set_xlabel('R')
    ax.set_ylabel('G')
    ax.set_zlabel('B')
    ax.set_title("Τα χρώματα της εικόνας και τα κέντρα των clusters")
    plt.show()


def show_centroid_colors(centroids):
    plt.figure(figsize=(16, 2))
    plt.imshow([centroids])
    plt.xticks(range(len(centroids)))
    plt.yticks([])
    plt.title("Τα χρώματα που επέλεξε ο k-means")
    plt.show()


def compare_images(original_img, compressed_img, K):
    _, axes = plt.subplots(1, 2, figsize=(16, 8))
    axes[0].imshow(original_img)
    axes[0].set_title("Αρχική εικόνα")
    axes[0].set_axis_off()
    axes[1].imshow(compressed_img)
    axes[1].set_title(f"Συμπιεσμένη με {K} χρώματα")
    axes[1].set_axis_off()
    plt.show()
