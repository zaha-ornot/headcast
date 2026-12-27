"""픽셀 표정: 눈 36x16칸, 입 36x12칸. 규칙과 그림은 직접 만든 라디오 로봇의 표정을 그대로 옮겼다."""
import numpy as np

C = (255, 232, 190); PINK = (255, 92, 110); YEL = (255, 200, 60)
S = {k: v.split("/") for k, v in {
    "eye": ".####./######/######/######/######/######/######/.####.", "shut": "#######/#######",
    "arc": "..####../.######./###..###/##....##",
    "big": "..######../.########./######..##/######..##/##########/##########/##########/##########/.########./..######..",
    "ex": "##/##/##/##/../##"}.items()}


def put(g, s, cx, cy, c=C, flip=False):
    a = S[s]; h, w = len(a), len(a[0]); x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    for j, r in enumerate(a):
        for i, ch in enumerate(r[::-1] if flip else r):
            x, y = x0 + i, y0 + j
            if ch == "#" and 0 <= x < g.shape[1] and 0 <= y < g.shape[0]:
                g[y, x] = c


def smile(g, w=12, d=4, y=3, t=2, c=C):
    for x in range(18 - w, 18 + w):
        u = (x + .5 - 18) / w
        q = int(round(y + d * (1 - u * u)))
        g[max(q, 0):min(q + t, 12), x] = c


def mouth(g, w, h, y=6, c=C, tongue=False, flat=False):
    j = np.arange(12)
    for x in range(36):
        u = (x + .5 - 18) / w
        if abs(u) < 1:
            k = h * np.sqrt(1 - abs(u) ** 2.6)
            a, b = (y - h / 2, y - h / 2 + k) if flat else (y - k / 2, y + k / 2)
            on = (a <= j + .5) & (j + .5 < b)
            g[on, x] = c
            if tongue and abs(u) < .55:
                g[on & (j >= y + h * .12), x] = PINK
    for r in range(12):
        if 0 < g[r].any(1).sum() < 5 and w > 5:
            g[r] = 0


def one_eye(e, cx, closed, dx, dy):
    h = int(round(8 * (1 - min(max(closed, 0), 1))))
    if h <= 2:
        put(e, "shut", cx + dx, 9)
        return
    x0, y0 = int(round(cx - 3)) + dx, 8 - h // 2 + dy
    e[y0:y0 + h, x0:x0 + 6] = C
    for y in (y0, y0 + h - 1):
        e[y, x0] = e[y, x0 + 5] = 0


def grid(blink, gaze, jaw, smiling, joy=False, wow=False):
    """-> 28x36x3. blink = (their left eye = picture right, their right eye)."""
    g = np.zeros((28, 36, 3), np.uint8)
    e, m = g[:16], g[16:]
    dx, dy = int(np.clip(round(gaze[0] * 3), -3, 3)), int(np.clip(round(-gaze[1] * 2), -2, 2))
    if joy:
        put(e, "arc", 8.5 + dx, 8); put(e, "arc", 27.5 + dx, 8)
    elif wow:
        put(e, "big", 8.5, 8); put(e, "big", 27.5, 8, flip=True); put(e, "ex", 18, 8, YEL)
    else:
        one_eye(e, 8.5, blink[1], dx, dy); one_eye(e, 27.5, blink[0], dx, dy)
    if jaw < .10:
        smile(m, 12, 4 if smiling > .45 else 2, 3)
    elif smiling > .55:
        mouth(m, 12 if smiling > .8 else 11, 2.5 + 6.5 * min(jaw, 1), 6, tongue=jaw > .6, flat=True)
    else:
        mouth(m, 10 - 3 * min(jaw, 1), 2 + 7 * min(jaw, 1))
    return g
