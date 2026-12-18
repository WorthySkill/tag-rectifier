"""Find the card, flatten it, then run a small ISP-style clean-up before OCR."""
import cv2
import numpy as np

OUT = (1350, 840)


def _order(q):
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(1))), 0)
    s = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
    return q if s[0] + s[2] >= s[1] + s[3] else np.roll(q, 1, 0)


def find_card(img):
    """Shadow edges cut the card, so collect edge points and fit the best four-line outline."""
    s = 640 / img.shape[1]
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    # Log brightness turns the shadow into a constant offset; local contrast evens it out.
    g = np.log1p(small.astype(np.float32))
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    best, score = None, 0
    masks = []
    e = np.zeros(g.shape[:2], np.uint8)
    for ch in cv2.split(g):
        e |= cv2.Canny(cv2.medianBlur(ch, 5), 20, 60)
    masks.append(cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    lum = cv2.GaussianBlur(small.max(2).astype(np.float32), (0, 0), 2)
    for block in (151, 251):  # card = brighter than its surroundings, judged locally
        m = (lum > 1.12 * cv2.blur(lum, (block, block))).astype(np.uint8) * 255
        masks.append(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8)))
    near = cv2.dilate(e, np.ones((5, 5), np.uint8)) > 0

    def consider(q):
        nonlocal best, score
        area = cv2.contourArea(q) / e.size
        if area < 0.08 or area > 0.9 or not cv2.isContourConvex(q.astype(np.int32)):
            return
        sd = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
        ratio = (sd[0] + sd[2]) / (sd[1] + sd[3])
        if not 1.2 < max(ratio, 1 / ratio) < 2.2:
            return
        line = np.zeros_like(e)
        cv2.polylines(line, [q.astype(np.int32)], True, 255, 2)
        val = near[line > 0].mean() ** 2 * area
        if val > score:
            best, score = q, val
    for m in masks:
        for c in sorted(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea, reverse=True)[:4]:
            hull = cv2.convexHull(c)
            for eps in (0.02, 0.04, 0.07):
                a = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32)
                if len(a) == 4:
                    consider(a)
            consider(cv2.boxPoints(cv2.minAreaRect(hull)))
    lines = cv2.HoughLines(e, 1, np.pi / 180, 85)
    if lines is not None:  # outline from line intersections, robust to a broken contour
        keep = []
        for rho, th in np.asarray(lines).reshape(-1, 2):
            if all(abs(abs(rho) - abs(r)) > 14 or abs(np.sin(th - t)) > 0.15 for r, t in keep):
                keep.append((rho, th))
            if len(keep) == 12:
                break
        import itertools
        ab = [(np.array([np.cos(t), np.sin(t)]), r, t) for r, t in keep]
        pairs = [(p, q) for p, q in itertools.combinations(ab, 2) if abs(np.sin(p[2] - q[2])) < 0.4]
        for (a1, a2), (b1, b2) in itertools.combinations(pairs, 2):
            if abs(np.sin(a1[2] - b1[2])) < 0.75:
                continue
            q = np.float32([np.linalg.solve(np.stack([u[0], v[0]]), [u[1], v[1]]) for u, v in ((a1, b1), (a1, b2), (a2, b2), (a2, b1))])
            if (q > -10).all() and (q[:, 0] < e.shape[1] + 10).all() and (q[:, 1] < e.shape[0] + 10).all():
                consider(q)
    return None if best is None else _order(best / s).astype(np.float32)


def rectify(img, q):
    H = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [OUT[0], 0], OUT, [0, OUT[1]]]))
    return cv2.warpPerspective(img, H, OUT, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def relight(card):
    """Divide by the local paper colour: white balance done per region, so sun and shade both come out white.

    The paper colour is a morphological closing (dilate, then erode). It removes thin dark strokes
    but, unlike a blur, keeps the shadow edge exactly where it is.
    """
    small = cv2.resize(card, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 3)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    paper = cv2.GaussianBlur(cv2.medianBlur(paper, 5), (0, 0), 1.5)
    paper = (cv2.resize(paper, card.shape[1::-1], interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255) ** 2.2
    lin = (card.astype(np.float32) / 255) ** 2.2
    return np.uint8(255 * np.clip(lin / (paper + 0.002), 0, 1) ** (1 / 2.2))


def clahe(card, clip=2.0):
    lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clip, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance(card):
    return clahe(relight(cv2.bilateralFilter(card, 9, 35, 5)), 1.2)
