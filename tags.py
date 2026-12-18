"""Invented pilgrim cards and luggage tags, photographed in harsh mixed light. No real person's data."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIRST = "OMAR LAYLA YUSUF MARIAM KARIM SALMA HASSAN NOUR TAREK AMINA".split()
LAST = "ELSAYED FAHMY MANSOUR HADDAD RAHMAN SALEM NASSER AZIZ".split()
CITY = "CAIRO JAKARTA LAGOS ISTANBUL DHAKA KARACHI RABAT AMMAN".split()
font = lambda s: ImageFont.truetype("DejaVuSans.ttf", s)


def make(rng):
    pick = lambda a: a[rng.integers(len(a))]
    tag = rng.random() < 0.5
    lines = [f"{pick(FIRST)} {pick(LAST)}", f"ID {rng.integers(10**7, 10**8)}", f"GROUP {pick('ABCDEFGH')}{rng.integers(10, 99)}",
             f"HOTEL {rng.integers(1, 60)} ROOM {rng.integers(100, 999)}", f"FROM {pick(CITY)}"]
    if tag:
        lines[1] = f"BAG {rng.integers(10**7, 10**8)}"
    w, h = 900, 560
    im = Image.new("RGB", (w, h), (250, 250, 246))
    d = ImageDraw.Draw(im)
    col = (20, 110, 90) if not tag else (170, 60, 40)
    d.rectangle([0, 0, w, 92], fill=col)
    d.text((36, 20), "LUGGAGE TAG" if tag else "PILGRIM CARD", font=font(46), fill="white")
    for i, t in enumerate(lines):
        d.text((40, 125 + 82 * i), t, font=font(44 if i else 50), fill=(35, 35, 45))
    for i in range(34):  # barcode strip
        x = 742 + i * 4
        if rng.random() < 0.55:
            d.rectangle([x, 130, x + 2, 290], fill=(30, 30, 30))
    return np.array(im)[:, :, ::-1].copy(), lines


def photograph(card, rng, W=1100, H=800):
    h, w = card.shape[:2]
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    ground = np.float32((95, 115, 135)) + cv2.GaussianBlur(rng.normal(0, 60, (H, W)).astype(np.float32), (0, 0), 1.2)[..., None]
    a, s = rng.uniform(-0.3, 0.3), rng.uniform(0.68, 0.8)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
    q = (np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ R.T + (W / 2, H / 2) + rng.uniform(-45, 45, (4, 2))).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q)
    img = cv2.warpPerspective(card.astype(np.float32), M, (W, H), dst=ground.copy(), borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_AREA)
    lin = (np.clip(img, 0, 255) / 255) ** 2.2
    # Hard shadow edge across the card, warm sun on one side, blue sky light in the shade.
    th, off = rng.uniform(0, np.pi), rng.uniform(-110, 110)
    side = (x - W / 2) * np.cos(th) + (y - H / 2) * np.sin(th) - off
    sun = 1 / (1 + np.exp(-side / 4))[..., None]
    light = sun * np.float32((0.95, 1.18, 1.35)) * rng.uniform(1.0, 1.35) + (1 - sun) * np.float32((0.2, 0.15, 0.11)) * rng.uniform(0.25, 0.7)
    gx, gy = rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.7) * H
    glare = 0.10 * np.exp(-((x - gx) ** 2 + (y - gy) ** 2) / (2 * 120.0 ** 2))[..., None] * sun
    out = np.clip(lin * light + glare, 0, 1) ** (1 / 2.2) * 255
    out = cv2.GaussianBlur(out, (0, 0), 0.9) + rng.normal(0, 7, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8), q
