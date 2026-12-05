# -*- coding: utf-8 -*-
"""Generate figures for lab2_report.docx."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = r"C:\Users\KutovoySergey\Desktop\yaPractice\docs\figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

NAVY = "#1F3864"
BLUE = "#2E75B6"
LIGHT = "#DEEAF6"
PALE = "#F4F7FB"
GRAY = "#7F7F7F"
ACCENT = "#C55A11"
GREEN = "#548235"


def box(ax, x, y, w, h, text, fc=LIGHT, ec=BLUE, fs=9, bold=False, tc="#1a1a1a", lw=1.2):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                       linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal",
            linespacing=1.2)


def arrow(ax, x1, y1, x2, y2, color=BLUE, lw=1.3, rad=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                        color=color, linewidth=lw,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)


# ---------------------------------------------------------------- Figure 1
fig, ax = plt.subplots(figsize=(6.3, 4.35))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

stages = [
    ("1", "Конфигурация",
     "config.py и аргументы CLI:\n--num_envs, --max_iters, --learning_rate, --gripper_box"),
    ("2", "Создание среды",
     "registry.load(ENV_NAME) и RSLRLBraxWrapper(num_actors=num_envs)"),
    ("3", "Сбор опыта",
     "rollout-батч num_envs × num_steps_per_env: 4096 × 40 = 163 840 переходов"),
    ("4", "Обновление политики",
     "PPO: 4 эпохи × 8 мини-батчей на собранном батче"),
    ("5", "Сохранение результата",
     "чекпоинты и logs/<exp>/config.json с числом сред и весами наград"),
]

x0, w = 0.025, 0.95
h, gap = 0.145, 0.022
top = 0.845
for i, (num, title, desc) in enumerate(stages):
    y = top - i * (h + gap)
    ax.add_patch(FancyBboxPatch((x0, y), w, h,
                                boxstyle="round,pad=0.008,rounding_size=0.02",
                                linewidth=1.0, edgecolor="#C9D3E3", facecolor=PALE))
    ax.add_patch(Circle((x0 + 0.055, y + h / 2), 0.030, facecolor=NAVY, edgecolor="none", zorder=3))
    ax.text(x0 + 0.055, y + h / 2 - 0.001, num, ha="center", va="center", color="white",
            fontsize=9, fontweight="bold", zorder=4)
    ax.text(x0 + 0.105, y + h - 0.045, title, ha="left", va="center", fontsize=10.5,
            color=NAVY, fontweight="bold")
    ax.text(x0 + 0.105, y + 0.043, desc, ha="left", va="center", fontsize=8.3,
            color="#333333", linespacing=1.22)

ax.text(0.5, 0.035, "Конфигурация определяет условия генерации данных на каждом запуске train.py",
        ha="center", va="center", fontsize=8.2, color=GRAY, style="italic")
fig.tight_layout(pad=0.1)
fig.savefig(os.path.join(OUT, "fig1_pipeline.png"), dpi=300)
plt.close(fig)


# ---------------------------------------------------------------- Figure 2
fig, ax = plt.subplots(figsize=(6.3, 2.9))
names = ["box_target", "gripper_box", "robot_target_qpos", "no_floor_collision"]
labels = ["Перемещение куба\nк цели (box_target)",
          "Приближение захвата\nк кубу (gripper_box)",
          "Целевая поза руки\n(robot_target_qpos)",
          "Отсутствие контакта\nс полом (no_floor_collision)"]
vals = [8.0, 4.0, 0.3, 0.25]
colors = [BLUE, ACCENT, "#8FAADC", "#A6A6A6"]
bars = ax.barh(range(len(vals)), vals, color=colors, height=0.58, edgecolor="none")
ax.set_yticks(range(len(vals)))
ax.set_yticklabels(labels, fontsize=8.3, linespacing=1.1)
ax.invert_yaxis()
ax.set_xlim(0, 9.2)
ax.set_xlabel("Вес компоненты в reward_config.scales", fontsize=9, color="#333333")
ax.tick_params(axis="x", labelsize=8, colors="#555555")
ax.tick_params(axis="y", length=0)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#BFBFBF")
ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, linestyle=":")
ax.set_axisbelow(True)
for b, v in zip(bars, vals):
    label = str(v).replace(".", ",")
    ax.text(b.get_width() + 0.12, b.get_y() + b.get_height() / 2,
            label, va="center", fontsize=9, color="#1a1a1a", fontweight="bold")
ax.text(8.95, 3.45, "сумма весов не нормируется:\nважен вклад компоненты",
        ha="right", va="bottom", fontsize=7.5, color=GRAY, style="italic")
fig.tight_layout(pad=0.2)
fig.savefig(os.path.join(OUT, "fig2_rewards.png"), dpi=300)
plt.close(fig)


# ---------------------------------------------------------------- Figure 3
fig, ax = plt.subplots(figsize=(6.3, 2.75))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

boxes = [
    (0.010, "Сбор rollouts\nтекущей политикой"),
    (0.258, "Оценка преимуществ\n(GAE: gamma, lam)"),
    (0.506, "4 эпохи × 8 мини-батчей\nна одном батче"),
    (0.754, "Обновление\nactor и critic"),
]
w, h, y = 0.225, 0.30, 0.52
for x, text in boxes:
    box(ax, x, y, w, h, text, fs=8.5)
for i in range(3):
    x1 = boxes[i][0] + w + 0.002
    x2 = boxes[i + 1][0] - 0.002
    arrow(ax, x1, y + h / 2, x2, y + h / 2, lw=1.4)

# feedback routed below the boxes
x_right = 0.8665
x_left = 0.1225
y_fb = 0.33
ax.plot([x_right, x_right], [y, y_fb], color=ACCENT, lw=1.4)
ax.plot([x_right, x_left], [y_fb, y_fb], color=ACCENT, lw=1.4)
arrow(ax, x_left, y_fb, x_left, y - 0.005, color=ACCENT, lw=1.4)
ax.text(0.5, 0.195, "следующая итерация: до max_iters = 1001", ha="center", va="center",
        fontsize=8.6, color=ACCENT, style="italic")
ax.text(0.5, 0.925, "on-policy: данные собираются текущей версией политики",
        ha="center", va="center", fontsize=8.2, color=GRAY)
fig.tight_layout(pad=0.12)
fig.savefig(os.path.join(OUT, "fig3_ppo_loop.png"), dpi=300)
plt.close(fig)


# ---------------------------------------------------------------- Figure 4
fig, ax = plt.subplots(figsize=(6.3, 3.55))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

cols = [
    (0.020, "yaPractice", "train.py\nconfig.py\ndevice_utils.py", LIGHT, BLUE),
    (0.258, "mujoco_playground", "PandaPickCube\nreward_config.scales\nпараметры среды", "#FFF2E8", ACCENT),
    (0.496, "RSL-RL", "OnPolicyRunner\nPPO\nactor и critic", "#EAF1E4", GREEN),
    (0.734, "logs/<exp>/", "config.json\nmodel_*.pt\nвидео", PALE, GRAY),
]
w, h, y = 0.226, 0.43, 0.36
for x, title, body, fc, ec in cols:
    box(ax, x, y, w, h, "", fc=fc, ec=ec, lw=1.4)
    ax.text(x + w / 2, y + h - 0.070, title, ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=ec, linespacing=1.1)
    ax.text(x + w / 2, y + h / 2 - 0.055, body, ha="center", va="center",
            fontsize=7.9, color="#222222", linespacing=1.35)

for x in (0.246, 0.484, 0.722):
    arrow(ax, x - 0.002, y + h / 2, x + 0.014, y + h / 2, color=GRAY, lw=1.5)

# CLI band
ax.add_patch(FancyBboxPatch((0.020, 0.105), 0.940, 0.115,
                            boxstyle="round,pad=0.008,rounding_size=0.02",
                            linewidth=1.0, edgecolor="#C9D3E3", facecolor=PALE))
ax.text(0.5, 0.163, "CLI-переопределения в train.py:  --num_envs   --max_iters   --learning_rate   --gripper_box",
        ha="center", va="center", fontsize=8.2, color=NAVY)
arrow(ax, 0.133, 0.225, 0.133, 0.352, color=NAVY, lw=1.3)
fig.tight_layout(pad=0.1)
fig.savefig(os.path.join(OUT, "fig4_project_map.png"), dpi=300)
plt.close(fig)

print("Saved:")
for name in ["fig1_pipeline.png", "fig2_rewards.png", "fig3_ppo_loop.png", "fig4_project_map.png"]:
    p = os.path.join(OUT, name)
    print(p, os.path.getsize(p))
