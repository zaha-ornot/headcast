"""원본과 결과를 나란히 놓은 비교 영상(소리 포함)을 만든다.
python tools/compare.py 원본 결과 저장할이름.mp4 [--start 결과가 시작된 원본 초] [--cx 얼굴의 가로 위치 0~1] [--w 잘라낼 폭 비율] [--gain 소리 배율] [--h 높이]"""
import argparse, os, sys
import cv2
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from headcast.media import Frame, Writer, frames, probe

ap = argparse.ArgumentParser()
for x in ("src", "res", "out"):
    ap.add_argument(x)
ap.add_argument("--start", type=float, default=0); ap.add_argument("--cx", type=float, default=.5); ap.add_argument("--w", type=float, default=.5); ap.add_argument("--gain", type=float, default=1); ap.add_argument("--h", type=int, default=1080)
a = ap.parse_args()
H, HW, info = a.h, 960, probe(a.res)
lab = [cv2.imdecode(np.fromfile(os.path.join(ROOT, "assets", f"label_{n}.png"), np.uint8), 0) for n in ("orig", "robot")]


def half(f, l):
    out = []
    for p, k in ((f.y, 1), (f.u, 2), (f.v, 2)):
        h, w = p.shape; cw = int(w * a.w); x = int(np.clip(a.cx * w - cw / 2, 0, w - cw)); p = p[:, x:x + cw]
        tw, th = HW // k, H // k; s = max(tw / cw, th / h); p = cv2.resize(p, (max(tw, round(cw * s)), max(th, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        x = (p.shape[1] - tw) // 2; out.append(p[:th, x:x + tw].copy())
    h, w = l.shape; r = out[0][H - 40 - h:H - 40, 40:40 + w]; r[:] = np.where(l > 90, 235, np.where(l > 0, r * .3 + 16 * .7, r))
    for c in out[1:]:
        r = c[(H - 40 - h) // 2:(H - 40) // 2, 20:20 + w // 2]; r[:] = np.where(l[::2, ::2] > 0, 128, r)
    return out


w = None
for f, g in zip(frames(a.src, a.start, info["duration"]), frames(a.res)):
    A, B = half(f, lab[0]), half(g, lab[1])
    o = Frame(*[np.hstack(x) for x in zip(A, B)], g.t, g.bt709, g.full)
    if w is None:
        w = Writer(a.out, HW * 2, H, info["fps"], o, a.res); w.gain = a.gain
    w.write(o)
w.close()
