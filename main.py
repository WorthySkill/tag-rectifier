"""Usage:
  python main.py fix photo.jpg      rectify and clean one photo, print the OCR text
  python main.py eval               OCR character accuracy after each stage, on generated cards
  python main.py demo
"""
import argparse

import cv2
import numpy as np
import pytesseract

import rectifier as R
import tags
from utils import caption, fit, read, row, save_gif, save_results


def ocr(img, lang="eng"):
    return pytesseract.image_to_string(img, lang=lang, config="--psm 11")


def edit(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def char_accuracy(text, lines):
    """Best matching OCR line for each true line, so a misread header does not shift everything."""
    got = [t.strip().upper() for t in text.splitlines() if t.strip()] or [""]
    n = sum(map(len, lines))
    return 1 - sum(min(min(edit(l, g) for g in got), len(l)) for l in lines) / n


def stages(photo):
    q = R.find_card(photo)
    if q is None:
        return None, {}
    flat = R.rectify(photo, q)
    return q, {"rectified": flat, "rectified + CLAHE": R.clahe(flat), "rectified + relight + CLAHE": R.enhance(flat)}


def evaluate(n=40):
    rng, acc, found, corner = np.random.default_rng(0), {}, 0, []
    for _ in range(n):
        card, lines = tags.make(rng)
        photo, q0 = tags.photograph(card, rng)
        q, st = stages(photo)
        acc.setdefault("raw photo", []).append(char_accuracy(ocr(photo), lines))
        if q is not None:
            e = np.linalg.norm(q - q0, axis=1).mean()
            found += e < 15
            if e < 15:
                corner.append(e)
        for k in ("rectified", "rectified + CLAHE", "rectified + relight + CLAHE"):
            acc.setdefault(k, []).append(char_accuracy(ocr(st[k]), lines) if st else 0)
    save_results({"photos": n, "card_outline_found_pct": round(100 * found / n, 1), "mean_corner_error_px": round(float(np.mean(corner)), 2),
                  "ocr_character_accuracy_pct": {k: round(100 * float(np.mean(v)), 1) for k, v in acc.items()}})


def demo():
    rng, fr = np.random.default_rng(8), []
    while len(fr) < 5:
        card, lines = tags.make(rng)
        photo, q0 = tags.photograph(card, rng)
        q, st = stages(photo)
        if q is None:
            continue
        v = photo.copy()
        cv2.polylines(v, [q.astype(int)], True, (60, 220, 60), 4, cv2.LINE_AA)
        good = st["rectified + relight + CLAHE"]
        fr.append(row([caption(cv2.resize(v, (500, 340)), f"Photo: OCR reads {100 * char_accuracy(ocr(photo), lines):.0f}% of characters"),
                       caption(cv2.resize(good, (546, 340), interpolation=cv2.INTER_AREA), f"Fixed: OCR reads {100 * char_accuracy(ocr(good), lines):.0f}%")], 374))
    save_gif(fr, ms=1600, width=960)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fix", "eval", "demo"])
    ap.add_argument("photo", nargs="?")
    ap.add_argument("--lang", default="eng", help="Tesseract language, e.g. ara+eng")
    a = ap.parse_args()
    if a.cmd == "fix":
        q, st = stages(read(a.photo))
        if q is None:
            raise SystemExit("Card outline not found")
        cv2.imwrite("fixed.png", st["rectified + relight + CLAHE"])
        print(ocr(st["rectified + relight + CLAHE"], a.lang))
    else:
        evaluate() if a.cmd == "eval" else demo()
