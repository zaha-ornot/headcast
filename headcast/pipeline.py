"""video + chosen characters -> finished video."""
import os
import time
from queue import Queue
from threading import Thread

import numpy as np

from . import heads
from .faces import KEYS, analyze
from .media import Writer, frames
from .pixel import grid
from .render import IDS, Renderer

K = {n: i for i, n in enumerate(KEYS)}


def expression(bs, q):
    """Raw face values -> what the characters understand, measured against each person's own resting face."""
    g = lambda *n: np.mean([bs[:, K[x]] for x in n], 0)
    lo = lambda v, p=30: v - np.percentile(v, p)
    blink = []
    for n in ("eyeBlinkLeft", "eyeBlinkRight"):
        v = bs[:, K[n]] - 0.45 * bs[:, K["eyeLookDownLeft"]]        # looking down also lowers the lids
        rest = np.percentile(v, 25)
        full = max(np.percentile(v, 98), rest + 0.35)
        x = np.clip((v - rest - 0.12 * (full - rest)) / (0.72 * (full - rest)), 0, 1)
        blink.append(x * x * (3 - 2 * x))
    # turned away, the far eye is guesswork: let the near one speak for both
    turn = 2 * (q[:, 1] * q[:, 3] + q[:, 0] * q[:, 2])                          # + faces picture right
    w = np.clip((np.abs(turn) - 0.28) / 0.15, 0, 1)
    near = np.where(turn > 0, blink[1], blink[0])
    blink = [b * (1 - w) + near * w for b in blink]
    both = np.maximum(*blink)                              # people rarely wink; noise often looks like it
    blink = [np.where(np.abs(blink[0] - blink[1]) < 0.6, both, b) for b in blink]
    gap = np.clip((lo(bs[:, -1], 8) - 0.015) * 1.9, 0, 1)
    jaw = np.clip(np.maximum(gap, (lo(bs[:, K["jawOpen"]], 10) - 0.02) * 1.15), 0, 1)
    smile = g("mouthSmileLeft", "mouthSmileRight")
    brow = lo(g("browInnerUp", "browOuterUpLeft", "browOuterUpRight"), 40) * 1.8 - lo(g("browDownLeft", "browDownRight"), 40) * 1.5
    gx = g("eyeLookOutLeft") - g("eyeLookInLeft")
    gy = g("eyeLookUpLeft") - g("eyeLookDownLeft")
    return dict(blink=np.stack(blink, 1), jaw=jaw, smile=np.clip((smile - 0.6 * np.percentile(smile, 20)) * 1.1 + 0.1, 0, 1),
                pucker=np.clip(lo(g("mouthPucker")) * 0.9 + lo(g("mouthFunnel")) * 0.8, 0, 1),
                brow=np.clip(brow, -1, 1), frown=np.clip(lo(g("mouthFrownLeft", "mouthFrownRight")) * 1.5, 0, 1),
                gaze=np.clip(np.stack([gx - np.median(gx) * 0.5, gy - np.median(gy) * 0.7], 1) * 1.5, -1, 1))


def moods(face, fps):
    """Stretches where the whole face changes: laughing eyes, wide-eyed surprise. Short flickers are dropped."""
    def hold(v, on, off, least):
        out, cur = np.zeros(len(v), bool), False
        for i, x in enumerate(v):
            cur = x > (off if cur else on)
            out[i] = cur
        edge = np.flatnonzero(np.diff(np.concatenate([[0], out.astype(int), [0]])))
        for a, b in zip(edge[::2], edge[1::2]):
            if b - a < least * fps:
                out[a:b] = False
        return out
    k = np.ones(max(1, int(fps * .3))); k /= len(k)
    s = np.convolve(face["smile"], k, "same")
    joy = hold(s, .74, .60, .4)
    wow = hold(np.convolve(face["brow"], k, "same") * np.clip(face["jaw"] * 2, 0, 1), .62, .35, .25) & ~joy
    return dict(smile=s, joy=joy, wow=wow)


def pixels(face, j, step):
    """The face is redrawn 15 times a second, not every frame: it should read as pixel animation."""
    a = j // step * step
    w = slice(a, a + step)
    return grid(face["blink"][w].max(0), face["gaze"][w].mean(0), face["jaw"][w].mean(), face["smile"][a], face["joy"][a], face["wow"][a])


def lighting(tr, ref):
    """Light from the side whose cheek is brighter; overall level follows how the face's light changes."""
    lum = tr["lum"]
    lr = np.clip(np.log((lum[:, 1] + .03) / (lum[:, 0] + .03)) * 0.9, -.8, .8)
    level = np.clip(lum[:, :2].mean(1) / max(ref, .05), .5, 1.4) * np.clip(.38 + .62 * lum[:, 2], .45, 1.0)
    out = []
    for s, v in zip(lr, level):
        d = np.array([s, .55, .75])
        out.append(dict(dir=d / np.linalg.norm(d), key=v * np.array([1.12, 1.09, 1.03]) * (1 + .25 * abs(s)),
                        amb=v * np.array([.50, .52, .56]) * (1 - .25 * abs(s))))
    return out


def prepare(result):
    """Everything per track that does not depend on the chosen character."""
    for p in result["people"]:
        ref = float(np.median(np.concatenate([t["lum"][:, :2].mean(1) for t in p["tracks"]])))
        for t, n in zip(p["tracks"], np.cumsum([0] + [len(t["x"]) for t in p["tracks"]])):
            t["light"] = lighting(t, ref)
        bs, q = [np.concatenate([t[k] for t in p["tracks"]]) for k in ("bs", "q")]
        face = expression(bs, q)                                                                    # one resting face per person
        values = heads.signals(bs, q, KEYS, face)
        n = 0
        for t in p["tracks"]:
            m = len(t["x"])
            t["face"] = {k: v[n:n + m] for k, v in face.items()}
            t["face"].update(moods(t["face"], result["info"]["fps"]))
            t["values"] = values[n:n + m]
            n += m
    return result


def scan(path, start=0.0, dur=0.0, progress=None, cancel=None):
    return prepare(analyze(path, start, dur, progress, cancel))


def render(path, result, cast, out, start=0.0, dur=0.0, progress=None, cancel=None):
    """cast: character id (or None to leave the face alone) for each person."""
    n = len(result["times"])
    todo = [[] for _ in range(n)]
    for p, name in zip(result["people"], cast):
        if name in IDS:
            for t in p["tracks"]:
                for j in range(len(t["x"])):
                    if t["i0"] + j < n:
                        todo[t["i0"] + j].append((t["k"][j], name, t, j))
    r, w, q, err = Renderer(), None, Queue(6), []
    part = out + ".part.mp4"
    step = max(1, round(result["info"]["fps"] / 15))

    def encode():
        try:
            while (fr := q.get()) is not None:
                w.write(fr)
        except Exception as e:
            err.append(e)
            while q.get() is not None:
                pass
    th = None
    try:
        for i, fr in enumerate(frames(path, start, dur)):
            if cancel and cancel():
                raise InterruptedError
            if err:
                break
            if w is None:
                w = Writer(part, *fr.size, result["info"]["fps"], fr, path, start, dur)
                th = Thread(target=encode, daemon=True)
                th.start()
            if i < n:
                for k, name, t, j in sorted(todo[i], key=lambda x: x[0]):           # far heads first
                    pose = dict(x=t["x"][j], y=t["y"][j], k=k, q=t["q"][j], face=pixels(t["face"], j, step), values=t["values"][j])
                    r.onto(fr, name, pose, t["light"][j])
            q.put(fr)
            if progress and i % 10 == 0:
                progress(i / n)
        if th:
            q.put(None); th.join(); th = None
        if err:
            raise err[0]
        w.close()
        os.replace(part, out)
        return w.encoder
    except BaseException:
        if th:
            q.put(None); th.join()
        if w:
            w.abort()
        if os.path.exists(part):
            os.remove(part)
        raise
    finally:
        r.close()


def main():
    import argparse
    ap = argparse.ArgumentParser(description="영상 속 얼굴에 캐릭터를 씌웁니다.")
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--cast", default=",".join(IDS), help="사람 순서대로 캐릭터: " + ", ".join(IDS))
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float, default=0)
    a = ap.parse_args()
    cast = a.cast.split(",")
    t0 = time.time()
    res = scan(a.video, a.start, a.dur)
    t1 = time.time()
    n = len(res["times"])
    print(f"분석 {t1 - t0:.1f}초 ({n / (t1 - t0):.0f}fps), {n}프레임, 장면 전환 {len(res['cuts'])}")
    for p in res["people"]:
        print(f"  사람 {p['id'] + 1}: 화면에 {p['share']:.0%}, 조각 {len(p['tracks'])}")
    enc = render(a.video, res, [cast[i % len(cast)] for i in range(len(res["people"]))], a.out, a.start, a.dur)
    print(f"그리기 {time.time() - t1:.1f}초 ({n / (time.time() - t1):.0f}fps), {enc}")


if __name__ == "__main__":
    main()
