# -*- coding: utf-8 -*-
"""Compose a two-frame figure from the saved baseline video."""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\KutovoySergey\Desktop\yaPractice"
OUT = os.path.join(ROOT, "docs", "figures", "fig5_simulator.png")
VIDEO = os.path.join(ROOT, "logs", "baseline", "baseline.mp4")

cap = cv2.VideoCapture(VIDEO)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frames = []
for frac in (0.08, 0.82):
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, int(total * frac)))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("frame read failed")
    frames.append(frame)
cap.release()

# target frame size
fw, fh = 900, 675
margins = 24
gap = 32
label_h = 84
canvas_w = margins * 2 + fw * 2 + gap
canvas_h = margins * 2 + fh + label_h
canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
draw = ImageDraw.Draw(canvas)

font_path = r"C:\Windows\Fonts\times.ttf"
font = ImageFont.truetype(font_path, 58)

labels = ["подход к кубу", "захват куба"]
for i, frame in enumerate(frames):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).resize((fw, fh), Image.LANCZOS)
    x = margins + i * (fw + gap)
    y = margins
    canvas.paste(img, (x, y))
    draw.rectangle([x, y, x + fw - 1, y + fh - 1], outline=(150, 150, 150), width=2)
    text = labels[i]
    tb = draw.textbbox((0, 0), text, font=font)
    tw = tb[2] - tb[0]
    draw.text((x + (fw - tw) / 2, y + fh + 12), text, fill=(0, 0, 0), font=font)

canvas.save(OUT, dpi=(300, 300))
print(OUT, canvas.size)
