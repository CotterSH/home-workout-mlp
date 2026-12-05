"""Render coordinate plots only. No source video or external font is needed."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

from scripts.compare import AUDIT, CASE, angle, load
from scripts.p3_train_mlp import RESULTS
from utils.clips import CLASSES, clips, raw_path
from utils.report import NAMES

BG, FG, LIGHT = "#101e32", "#f5f7fa", "#b0c2d5"
ORANGE, MINT = "#ffaf78", "#65e5cc"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def draw_pose(draw, pose, cx, color):
    # A fixed oblique view of 3D world landmarks. Preserve a common scale.
    x, y, z = pose.T
    xx = cx + (x * .94 + z * .341) * 160
    yy = 389 - (y * .99 - z * .14) * 160
    p = np.stack([xx, yy], axis=1)
    head = (p[7] + p[8]) / 2
    neck = (p[11] + p[12]) / 2
    def line(a, b, width, ink):
        draw.line([tuple(a), tuple(b)], fill=ink, width=width)
    def dot(pt, rad, fill, edge):
        a, b = pt
        draw.ellipse((a-rad, b-rad, a+rad, b+rad), fill=fill, outline=edge, width=2)
    line(neck, head, 6, FG)
    draw.polygon([tuple(p[i]) for i in (11, 12, 24, 23)], fill="#203b51")
    for a, b in [(11, 12), (11, 23), (12, 24), (23, 24)]:
        line(p[a], p[b], 4, FG)
    for i in (0, 1):
        for a, b in [(11, 13), (13, 15), (23, 25), (25, 27), (27, 31)]:
            line(p[a+i], p[b+i], 6, color if not i else FG)
    for i in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        dot(p[i], 5, color, BG)
    dot(head, 13, BG, FG)


def animate():
    row = next(r for r in clips() if raw_path(r).stem == CASE)
    motions = [load(raw_path(row)), load(AUDIT / f"{CASE}.npz")]
    views = read("subject_audit.csv")
    traces = [angle(p[:, 11:13], p[:, 13:15], p[:, 15:17]).mean(axis=1) for p in motions]
    assert len(motions[0]) == len(motions[1]) == int(row["frames"])
    fonts = {}
    def font(size, bold):
        if (size, bold) not in fonts:
            prop = FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
            fonts[size, bold] = ImageFont.truetype(findfont(prop), size)
        return fonts[size, bold]
    frames = []
    n = len(motions[0])
    for t in range(0, n, 2):
        image = Image.new("RGB", (1120, 476), BG)
        d = ImageDraw.Draw(image)
        def label(x, y, s, size=18, ink=FG, bold=False):
            d.text((x, y), s, fill=ink, font=font(size, bold), anchor="lt")
        label(32, 24, "Who did the model track?", 30, bold=True)
        label(763, 32, "JUMPING JACK    /    G06", 16, LIGHT, True)
        label(1005, 32, f"{t+1:02d} / {n}", 16, FG, True)
        d.line((32, 76, 1088, 76), "#34475e", 2)
        d.line((560, 100, 560, 416), "#34475e", 2)
        for i, (x, color, title) in enumerate([(32, ORANGE, "Full frame"), (589, MINT, "Left 25% removed")]):
            trace, v = traces[i], views[i]
            label(x, 100, title, 23, color, True)
            d.line((x, 394, x+186, 394), "#5d7186", 2)
            draw_pose(d, motions[i][t], x+96, color)
            a = x + 211
            label(a, 151, "Median hip position", 17, LIGHT)
            label(a, 181, f"{float(v['hip_x_median']):.1%} of frame width", 20, FG, True)
            d.line((a, 217, a+266, 217), "#4c6378", 4)
            pointer = a + float(v["hip_x_median"]) * 266
            d.ellipse((pointer-6, 211, pointer+6, 223), fill=color)
            label(a, 249, "Elbow angle", 17, LIGHT)
            label(a+189, 246, f"{trace[t]:.0f}°", 20, FG, True)
            points = [(a+j*266/(n-1), 332-54*val/180) for j, val in enumerate(trace)]
            d.line(points, fill="#51687f", width=3)
            if t:
                d.line(points[:t+1], fill=color, width=3)
            px, py = points[t]
            d.ellipse((px-5,py-5,px+5,py+5), fill=color)
            label(a, 355, "MLP score for jumping jack", 16, LIGHT)
            label(a, 379, f"{float(v['JumpingJack']):.1%}", 24, color, True)
        label(32, 434, "Same 71 frames and weights. Both views were classified as squat.", 18, FG)
        d.rectangle((0,470,int(1120*(t+1)/n),475), fill=MINT)
        frames.append(image.quantize(128, dither=Image.Dither.NONE))
    frames[0].save(RESULTS / "tracking.gif", save_all=True, append_images=frames[1:],
                   duration=100, loop=0, disposal=2)


def plot_features():
    data = read("motion_features.csv")
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=.105, bottom=.17, right=.96, top=.77)
    fig.text(.035, .90, "What separates the three exercises?", color=BG, fontsize=19, weight="bold")
    fig.text(.035, .823, "One point per development video   /   15 videos   /   Two of four features",
             fontsize=12, color="#445870")
    for k, name, col, marker in zip(CLASSES, NAMES, ["#305eae", "#bf521e", "#00745f"], "os^"):
        part = [r for r in data if r["split"] == "train" and r["video"].startswith("v_"+k+"_")]
        x = [float(r["knee_range_deg"]) for r in part]
        y = [float(r["trunk_tilt_deg"]) for r in part]
        ax.scatter(x, y, color=col, edgecolor="white", linewidth=1, s=135, marker=marker,
                   label=name, zorder=3)
    ax.grid(alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlim=(-3, 112), ylim=(-4, 97), xlabel="Knee angle range, 90th minus 10th percentile (°)",
           ylabel="Median torso tilt from vertical (°)")
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    fig.savefig(RESULTS / "motion_map.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    animate()
    plot_features()
