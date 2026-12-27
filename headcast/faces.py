"""Find every face, follow it through the video, and work out who is who.

analyze() returns {"info", "cuts", "times", "people": [{"id", "thumb", "share", "tracks": [...]}]}.
A track holds, for each frame i0..i0+n: x, y (head anchor, frame-height units), k (frame heights per cm),
q (head rotation, w x y z, relative to the viewing ray), bs (expression values), lum (left, right cheek light).
"""
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from .media import frames, probe, small_yuv, to_rgb

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "face_landmarker.task")
TAN = np.tan(np.radians(63 / 2))            # MediaPipe's built-in camera: 63 deg vertical view
LONG = 1920                                 # analysis size
KEYS = ["eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "mouthSmileLeft", "mouthSmileRight", "mouthPucker", "mouthFunnel",
        "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft", "browDownRight",
        "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft", "mouthFrownLeft", "mouthFrownRight",
        # only the heads that change shape (heads.py) use the rest
        "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
        "jawForward", "jawLeft", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthLeft", "mouthRight",
        "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthRollLower", "mouthRollUpper",
        "mouthShrugLower", "mouthShrugUpper", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
        "noseSneerLeft", "noseSneerRight"]
NB = len(KEYS) + 1                          # + measured lip gap


def quat(m):
    r = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
    K = np.array([[r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0],
                  [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
                  [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], 0],
                  [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r[0, 0] + r[1, 1] + r[2, 2]]])
    x, y, z, w = np.linalg.eigh(K)[1][:, -1]
    return np.array([w, x, y, z])


class Pool:
    """Landmarkers are not shareable between threads, so each worker borrows one."""

    def __init__(self, n):
        self.ex = ThreadPoolExecutor(n)
        self.one, self.many = Queue(), Queue()
        self.n = n
        for q, faces in ((self.one, 1), (self.many, 4)):
            for lm in self.ex.map(lambda _: self._make(faces), range(n)):
                q.put(lm)

    @staticmethod
    def _make(faces):
        many = faces > 1
        return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_faces=faces,
            min_face_detection_confidence=0.55 if many else 0.3, min_face_presence_confidence=0.6 if many else 0.5,
            output_face_blendshapes=not many, output_facial_transformation_matrixes=not many))

    def run(self, q, rgb):
        lm = q.get()
        try:
            return lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        finally:
            q.put(lm)

    def close(self):
        self.ex.shutdown()
        for q in (self.one, self.many):
            while not q.empty():
                q.get().close()


def crop(rgb, cx, cy, side, out=None):
    """Square cut-out, padded with black where it leaves the picture."""
    H, W = rgb.shape[:2]
    s = max(16, int(round(side)))
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    a, b, c, d = max(0, x0), max(0, y0), min(W, x0 + s), min(H, y0 + s)
    if c <= a or d <= b:
        return None, x0, y0, s
    im = rgb[b:d, a:c]
    if (c - a, d - b) != (s, s):
        im = cv2.copyMakeBorder(im, b - y0, y0 + s - d, a - x0, x0 + s - c, cv2.BORDER_CONSTANT)
    if out and s > out:
        im = cv2.resize(im, (out, out), interpolation=cv2.INTER_AREA)
    elif s < 192:
        im = cv2.resize(im, (192, 192), interpolation=cv2.INTER_CUBIC)
    return im, x0, y0, s


def tiles(W, H, fine):
    """Whole picture plus overlapping squares, because the detector misses faces that are small in view."""
    out = [(W / 2, H / 2, max(W, H))]
    S = min(W, H)
    for side in ([S, S / 2] if fine else [S]):
        nx = max(1, int(np.ceil((W - side) / (side * 0.6))) + 1) if W > side else 1
        ny = max(1, int(np.ceil((H - side) / (side * 0.6))) + 1) if H > side else 1
        for y in np.linspace(side / 2, H - side / 2, ny):
            for x in np.linspace(side / 2, W - side / 2, nx):
                out.append((x, y, side))
    return out


def search(pool, rgb, fine):
    H, W = rgb.shape[:2]

    def one(t):
        im, x0, y0, s = crop(rgb, *t, out=640)
        r = pool.run(pool.many, im)
        res = []
        for L in r.face_landmarks:
            p = np.array([[q.x, q.y] for q in L]) * s + (x0, y0)
            a, b = p.min(0), p.max(0)
            res.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, float(max(b - a))))
        return res
    found = []
    for res in pool.ex.map(one, tiles(W, H, fine)):
        for f in res:
            if f[2] > 0.035 * H and all(np.hypot(f[0] - g[0], f[1] - g[1]) > 0.5 * max(f[2], g[2]) for g in found):
                found.append(f)
    return found


def measure(pool, rgb, box):
    """Pose and expression of the face near box=(cx, cy, size). None if it is not there."""
    H = rgb.shape[0]
    im, x0, y0, s = crop(rgb, box[0], box[1], box[2] * 1.9, out=512)
    if im is None:
        return None
    r = pool.run(pool.one, im)
    if not r.face_landmarks or not r.facial_transformation_matrixes:
        return None
    p = np.array([[q.x, q.y] for q in r.face_landmarks[0]])
    px = p * s + (x0, y0)
    a, b = px.min(0), px.max(0)
    size = float(max(b - a))
    if not 0.5 < size / box[2] < 1.8:
        return None
    m = np.array(r.facial_transformation_matrixes[0])
    z = max(1.0, -m[2, 3])
    f = 0.5 / TAN                                        # crop side units
    sc = {c.category_name: c.score for c in r.face_blendshapes[0]}
    eye = np.linalg.norm(p[33] - p[263]) + 1e-6
    face_h = np.linalg.norm(p[10] - p[152]) + 1e-6
    gap = np.linalg.norm(p[13] - p[14]) / max(eye, face_h * 0.5)
    lum = []
    for i in (205, 425):                                 # cheeks: picture left, picture right
        c = (p[i] * im.shape[0]).astype(int)
        d = max(2, int(0.03 * im.shape[0]))
        patch = im[max(0, c[1] - d):c[1] + d, max(0, c[0] - d):c[0] + d]
        lum.append(float(patch.mean()) / 255 if patch.size else 0.5)
    lum.append(float(np.percentile(im[::8, ::8].max(2), 85)) / 255)      # how bright the place itself is
    return {"x": (x0 + s * (0.5 + f * m[0, 3] / z)) / H, "y": (y0 + s * (0.5 - f * m[1, 3] / z)) / H,
            "k": s * f / z / H, "q": quat(m), "bs": np.array([sc.get(n, 0) for n in KEYS] + [gap]), "lum": lum,
            "box": ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, size)}


def look(rgb, box):
    """Colour signature of hair and clothes, used to recognise a person again after a cut."""
    H, W = rgb.shape[:2]
    cx, cy, s = box
    out = []
    for x, y, w, h in ((cx, cy - 0.55 * s, 1.0 * s, 0.5 * s), (cx, cy + 1.35 * s, 1.8 * s, 1.0 * s)):
        a, b, c, d = [int(v) for v in (max(0, x - w / 2), max(0, y - h / 2), min(W, x + w / 2), min(H, y + h / 2))]
        if c - a < 4 or d - b < 4:
            out.append(None)
            continue
        lab = cv2.cvtColor(cv2.resize(rgb[b:d, a:c], (48, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
        hist = cv2.calcHist([lab], [0, 1, 2], None, [6, 12, 12], [0, 256, 64, 192, 64, 192])
        out.append(cv2.GaussianBlur(hist.reshape(6, 144), (3, 1), 0).ravel() / hist.sum())
    return out


def similar(a, b):
    v = [(float(np.sqrt(p * q).sum()), w) for p, q, w in zip(a, b, (0.35, 0.65)) if p is not None and q is not None]
    return sum(x * w for x, w in v) / sum(w for _, w in v) if v else 0.0


def drift(old, new, box):
    """Where a head went when its face cannot be read (profile, hand in front): follow the texture of the
    head itself from one luma picture to the next. None when there is too little to hold on to."""
    a, _, _, s = crop(old, box[0], box[1], box[2] * 1.7, out=256)
    b = crop(new, box[0], box[1], box[2] * 1.7, out=256)[0]
    if a is None or b is None:
        return None
    n = a.shape[0]
    mask = np.zeros((n, n), np.uint8)
    cv2.ellipse(mask, (n // 2, int(n * .47)), (int(n * .25), int(n * .32)), 0, 0, 360, 255, -1)
    p = cv2.goodFeaturesToTrack(a, 80, 0.01, 5, mask=mask)
    if p is None or len(p) < 10:
        return None
    kw = dict(winSize=(17, 17), maxLevel=3)
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **kw)
    r, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **kw)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p - r, axis=2).ravel() < 1.0)
    if ok.sum() < 8:
        return None
    M, inl = cv2.estimateAffinePartial2D(p[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl.sum() < 0.5 * ok.sum():
        return None
    c = np.array([n / 2, n / 2])
    d = (M[:, :2] @ c + M[:, 2] - c) * s / n
    return float(d[0]), float(d[1]), float(np.clip(np.hypot(M[0, 0], M[1, 0]), .95, 1.05))


def same_place(a, b):
    """Small pictures of two moments: is it still the same scene? Catches slow cross-fades that is_cut cannot."""
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b) > 0.4 * float(np.sqrt((a @ a) * (b @ b)) + 1e-6)


class Track:
    def __init__(self, i, d):
        self.d = {i: d}
        self.box, self.miss, self.v = d["box"], 0, np.zeros(2)
        self.looks, self.best, self.blind = [], None, 0

    def guess(self):
        return (self.box[0] + self.v[0], self.box[1] + self.v[1], self.box[2])

    def add(self, i, d):
        self.v = np.clip(np.subtract(d["box"][:2], self.box[:2]), -0.4 * d["box"][2], 0.4 * d["box"][2])
        self.d[i], self.box, self.miss, self.blind = d, d["box"], 0, 0

    def ghost(self, i, last, move, H):
        """No face this frame: carry the last pose along with the head. The turn is filled in later."""
        dx, dy, z = move
        o = self.d[last]
        self.box = (self.box[0] + dx, self.box[1] + dy, self.box[2] * z)
        self.d[i] = {"ghost": True, "x": o["x"] + dx / H, "y": o["y"] + dy / H, "k": o["k"] * z, "box": self.box}


def is_cut(a, b):
    if a is None:
        return False
    if np.abs(a - b).mean() < 18:
        return False
    h = [cv2.calcHist([x.astype(np.uint8)], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel() for x in (a, b)]
    return cv2.compareHist(h[0], h[1], cv2.HISTCMP_CORREL) < 0.75 or np.abs(a - b).mean() > 45


def analyze(path, start=0.0, dur=0.0, progress=None, cancel=None, pieces=None):
    """Following a face is sequential, so the video is cut into pieces that are analysed side by side and
    the tracks are sewn together where they meet."""
    info = probe(path)
    total = dur or max(0.1, info["duration"] - start)
    cores = os.cpu_count() or 4
    n = pieces or max(1, min(6, cores // 3, int(total / 4)))
    edges = [start + total * i / n for i in range(n + 1)]
    ends = edges[1:-1] + [start + dur if dur else 1e9]
    part, stop = [0.0] * n, []

    def report(i, v):
        part[i] = v
        if progress and i == 0:
            progress(min(1.0, sum(part) / n))

    def one(i):
        try:
            return _piece(path, edges[i], ends[i], info["fps"], total / n, max(2, min(4, cores // n)),
                          lambda v: report(i, v), lambda: bool(stop) or bool(cancel and cancel()))
        except BaseException:
            stop.append(1)
            raise
    with ThreadPoolExecutor(n) as ex:
        jobs = [ex.submit(one, i) for i in range(n)]
        errs = [j.exception() for j in jobs]
    real = [e for e in errs if e and not isinstance(e, InterruptedError)] or [e for e in errs if e]
    if real:
        raise real[0]
    tracks, cuts, times, tail = [], [], [], None
    for i, j in enumerate(jobs):
        t, c, tm, first, last = j.result()
        o = len(times)
        for x in t:
            x.d = {k + o: v for k, v in x.d.items()}
        if first is not None and is_cut(tail, first):
            cuts.append(o)
        tracks += t
        cuts += [k + o for k in c]
        times += [v + edges[i] - start for v in tm]
        tail = last if last is not None else tail
    cuts = [c for c, nxt in zip(cuts, cuts[1:] + [10 ** 9]) if nxt - c > 3]      # a cut through a blended frame is one cut
    for t in tracks:
        real = [k for k in t.d if "q" in t.d[k]]
        tail_ = int(info["fps"] * (6 if len(real) > 2 * info["fps"] else 1.5))     # how long to carry on when no face came back
        t.d = {k: v for k, v in t.d.items() if k <= max(real) + tail_}
        t.real = len(real)
    keep = [t for t in tracks if t.real >= max(4, info["fps"] * 0.35)]
    return {"info": info, "cuts": cuts, "times": times,
            "people": group(keep, cuts, len(times), info["fps"], lambda ts: rewind(path, start, times, cuts, ts, info["fps"]))}


def rewind(path, start, times, cuts, tracks, fps, reach=6.0):
    """Someone who enters a shot in profile is only recognised once they turn round: follow the head back
    in time from there, so the first seconds are covered too."""
    for t in tracks:
        a = min(t.d)
        lo = max([c for c in cuts if c <= a] + [0, a - int(reach * fps)])
        lo = max([lo] + [max(o.d) + 1 for o in tracks if o is not t and o.owner is t.owner and max(o.d) < a])
        if a - lo < 3 or t.real < fps:
            continue
        old = []
        for fr in frames(path, start + times[lo] - (0.5 / fps if lo else 0), times[a] - times[lo] + 1.8 / fps):
            w, h = fr.size
            k = min(1.0, 960 / max(w, h))
            old.append(cv2.resize(fr.y, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA))
        old = old[:a - lo + 1]
        if len(old) < a - lo + 1:
            continue
        H, W = old[0].shape
        d = t.d[a]
        g = H / (min(1.0, LONG / max(fr.size)) * fr.size[1])  # analysis pixels -> these pixels
        now = cv2.resize(old[-1], (64, 36), interpolation=cv2.INTER_AREA)
        box, blind = tuple(v * g for v in d["box"]), 0
        for i in range(a - 1, lo - 1, -1):
            m = drift(old[i + 1 - lo], old[i - lo], box)
            blind = 0 if m else blind + 1
            dx, dy, s = m or (0, 0, 1)
            box = (box[0] + dx, box[1] + dy, box[2] * s)
            if not same_place(cv2.resize(old[i - lo], (64, 36), interpolation=cv2.INTER_AREA), now):
                break
            if blind > 0.4 * fps or not (0 < box[0] < W and 0 < box[1] < H):
                break
            if any(i in o.d and np.hypot(o.d[i]["box"][0] * g - box[0], o.d[i]["box"][1] * g - box[1]) < 0.5 * box[2] for o in tracks if o is not t):
                break
            p = t.d[i + 1]
            t.d[i] = {"ghost": True, "x": p["x"] + dx / H, "y": p["y"] + dy / H, "k": p["k"] * s, "box": (box[0] / g, box[1] / g, box[2] / g)}


def _piece(path, start, end, fps, total, workers, progress, cancel):
    pool = Pool(workers)
    every = max(1, int(round(fps * 0.4)))
    live, done, cuts, times = [], [], [], []
    past = deque(maxlen=every * 2)                      # to follow a newly found face back in time
    small, first, since_cut = None, None, 0
    try:
        for i, fr in enumerate(frames(path, start, end - start)):
            if cancel():
                raise InterruptedError
            buf = small_yuv(fr, LONG)
            rgb = to_rgb(buf)
            times.append(fr.t)
            tiny = cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            first = tiny if first is None else first
            if is_cut(small, tiny):
                cuts.append(i)
                done += live
                live, since_cut = [], 0
                past.clear()
            small = tiny
            H, W = rgb.shape[:2]

            def follow(t):
                d = measure(pool, rgb, t.guess())
                if d or i - 1 not in t.d:
                    return d, None
                m = drift(past[-1][1][:H], buf[:H], t.box)
                if m:                                       # the head moved: look again where it is now
                    d = measure(pool, rgb, (t.box[0] + m[0], t.box[1] + m[1], t.box[2] * m[2]))
                return d, m
            for t, (d, m) in zip(live, pool.ex.map(follow, live)):
                if d:
                    t.add(i, d)
                    t.scene = tiny
                    continue
                t.miss += 1
                t.v = np.zeros(2)
                if not same_place(tiny, t.scene):
                    t.miss = 10 ** 6
                elif i - 1 in t.d:
                    t.blind = 0 if m else t.blind + 1
                    t.ghost(i, i - 1, m or (0, 0, 1), H)
            # two trackers that slid onto one face: keep the older
            for a in range(len(live)):
                for b in range(a + 1, len(live)):
                    A, B = live[a], live[b]
                    if not A.miss and not B.miss and np.hypot(A.box[0] - B.box[0], A.box[1] - B.box[1]) < 0.35 * A.box[2]:
                        young = B if len(B.d) <= len(A.d) else A
                        young.d.pop(i, None)
                        young.miss = 10 ** 6
                    elif bool(A.miss) != bool(B.miss) and np.hypot(A.box[0] - B.box[0], A.box[1] - B.box[1]) < 0.5 * A.box[2]:
                        lost = A if A.miss else B                    # a carried head ran into a real one
                        lost.d.pop(i, None)
                        lost.miss = 10 ** 6
            gone = [t for t in live if t.miss > fps * 12 or t.blind > every or not (0 < t.box[0] < W and 0 < t.box[1] < H)]
            done += gone
            live = [t for t in live if t not in gone]
            if since_cut % every == 0:
                for f in search(pool, rgb, since_cut % (every * 3) == 0):
                    near = [t for t in live if np.hypot(f[0] - t.box[0], f[1] - t.box[1]) < 0.6 * max(f[2], t.box[2])]
                    if any(not t.miss for t in near):
                        continue
                    d = measure(pool, rgb, f)
                    if not d:
                        continue
                    if near:
                        near[0].add(i, d)
                        near[0].v[:] = 0
                        near[0].scene = tiny
                        continue
                    t = Track(i, d)
                    t.scene = tiny
                    back = Track(i, d)
                    for j, old in reversed(past):
                        e = measure(pool, to_rgb(old), back.guess())
                        if not e or any(j in o.d and np.hypot(e["box"][0] - o.d[j]["box"][0], e["box"][1] - o.d[j]["box"][1])
                                        < 0.5 * e["box"][2] for o in live + done):
                            break
                        back.add(j, e)
                    t.d = dict(sorted(back.d.items()))
                    live.append(t)
            for t in live:
                if not t.miss and (t.best is None or i % (every * 2) == 0):
                    t.looks.append(look(rgb, t.box))
                    q = t.d[i]["q"]
                    front = 1 - 2 * (q[1] ** 2 + q[2] ** 2)
                    score = front * min(1, t.box[2] / 200)
                    if t.best is None or score > t.best[0]:
                        im = crop(rgb, t.box[0], t.box[1], t.box[2] * 1.7, out=200)[0]
                        t.best = (score, im.copy())
            past.append((i, buf))
            since_cut += 1
            if i % 10 == 0:
                progress(min(1.0, fr.t / total))
    finally:
        pool.close()
    return [t for t in done + live if t.d and t.best], cuts, times, first, small


def group(tracks, cuts, n, fps, extend=None):
    """Join tracks into people. Someone seen at the same moment as another track cannot be that person."""
    people = []
    for t in sorted(tracks, key=lambda t: min(t.d)):
        a, b = min(t.d), max(t.d)
        best = None
        for p in people:
            if any(min(o.d) <= b and max(o.d) >= a for o in p["t"]):
                continue
            o = p["t"][-1]
            e = max(o.d)
            same_shot = not any(e < c <= a for c in cuts)
            s = max(similar(x, y) for u in p["t"] for x in u.looks[::3] for y in t.looks[::3])
            if same_shot and (a - e) < 3 * fps:
                dist = np.hypot(*np.subtract(t.d[a]["box"][:2], o.d[e]["box"][:2])) / t.d[a]["box"][2]
                s += max(0, 0.4 - 0.2 * dist)
            if s > 0.62 and (best is None or s > best[0]):
                best = (s, p)
        if best:
            best[1]["t"].append(t)
        else:
            people.append({"t": [t]})
    for p in people:                                       # same shot, same place, short gap: one track
        out = []
        for t in p["t"]:
            if out:
                o = out[-1]
                a, e = min(t.d), max(o.d)
                far = np.hypot(*np.subtract(t.d[a]["box"][:2], o.d[e]["box"][:2])) / t.d[a]["box"][2]
                if a - e < 4 * fps and far < 1.0 and not any(e < c <= a for c in cuts):
                    o.d.update(t.d)
                    o.real += t.real
                    o.best = max(o.best, t.best, key=lambda b: b[0])
                    continue
            out.append(t)
        p["t"] = out
    # a hand or a pattern can pass for a face for a moment: someone seen that briefly in a long shot is not real
    edges = [0] + list(cuts) + [n]
    def real(p):
        i = min(p["t"][0].d)
        shot = next(b - a for a, b in zip(edges, edges[1:]) if a <= i < b)
        return sum(t.real for t in p["t"]) >= min(0.8 * fps, 0.4 * shot) and sum(t.real for t in p["t"]) >= 0.4 * sum(len(t.d) for t in p["t"])
    people = [p for p in people if real(p)]
    if extend:
        for p in people:
            for t in p["t"]:
                t.owner = p
        extend([t for p in people for t in p["t"]])
    people.sort(key=lambda p: -sum(len(t.d) for t in p["t"]))
    out = []
    for i, p in enumerate(people):
        top = max(p["t"], key=lambda t: t.best[0])
        tr = [clean(t, cuts, n, fps) for t in p["t"]]
        here = np.zeros(n, bool)
        for t in tr:
            here[t["i0"]:t["i0"] + len(t["x"])] = True
        out.append({"id": i, "thumb": top.best[1], "share": float(here.mean()), "tracks": tr})
    return out


def _smooth(x, sigma):
    if sigma < 0.3 or len(x) < 3:
        return x
    r = int(np.ceil(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, c], k, "valid") for c in range(x.shape[1])], 1)


def steady(x, scale, fps, slow=0.10, fast=0.018):
    """Smooth without lag (looks both ways in time): hard while still, barely while moving."""
    heavy, light = _smooth(x, slow * fps), _smooth(x, fast * fps)
    d = np.linalg.norm((heavy - light) / scale, axis=1, keepdims=True)
    w = _smooth(np.clip(d, 0, 1), 0.04 * fps)
    return heavy * (1 - w) + light * w


def clean(t, cuts, n, fps):
    idx = np.array(sorted(t.d))
    a, b = idx[0], idx[-1]
    hold = int(fps * 0.35)                              # face briefly lost (turned away): keep covering it
    lo = max([c for c in cuts if c <= a], default=0)
    hi = min([c for c in cuts if c > b], default=n)
    A, B = max(lo, a - hold), min(hi, b + 1 + hold)
    g = np.arange(A, B)
    seen = np.array([i for i in idx if "q" in t.d[i]])
    get = lambda key: np.array([np.atleast_1d(t.d[i][key]) for i in (seen if key in ("q", "bs", "lum") else idx)], float)
    fill = lambda v: np.stack([np.interp(g, idx if len(v) == len(idx) else seen, v[:, c]) for c in range(v.shape[1])], 1)
    # a carried stretch ends a little off from where the face is found again: spread that error over it
    for p, r in zip(seen[:-1], seen[1:]):
        if r - p > 1 and r - 1 in t.d and p + 1 in t.d:
            z = t.d[r - 1]
            ex, ey, ek = t.d[r]["x"] - z["x"], t.d[r]["y"] - z["y"], t.d[r]["k"] / z["k"]
            for i in range(p + 1, r):
                if i in t.d:
                    w = (i - p) / (r - p)
                    o = t.d[i]
                    t.d[i] = {**o, "x": o["x"] + w * ex, "y": o["y"] + w * ey, "k": o["k"] * ek ** w}
    q = get("q")
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    k = fill(np.log(get("k")))
    kk = np.exp(np.median(k))
    xy = steady(fill(np.hstack([get("x"), get("y")])), kk * 0.8, fps)
    k = np.exp(_smooth(k, 0.12 * fps))
    q = steady(fill(q), 0.035, fps)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    bs = fill(get("bs"))
    bs = np.hstack([_smooth(bs[:, :2], 0.008 * fps), _smooth(bs[:, 2:3], 0.014 * fps),
                    _smooth(bs[:, 3:-1], 0.05 * fps), _smooth(bs[:, -1:], 0.014 * fps)])
    lum = _smooth(fill(get("lum")), 0.3 * fps)
    return {"i0": int(A), "x": xy[:, 0], "y": xy[:, 1], "k": k[:, 0], "q": q, "bs": bs, "lum": lum}
