"""Heads that change shape: goblin, raccoon, machine robot, glow face.

No model files: every head is built from formulas, and each frame its points are worked out again from
the face values (ARKit names, the ones MediaPipe gives). So lids close along the eyeball and the jaw
turns on its hinge, instead of sliding in straight lines the way blend shapes would.
Only numpy here; heads_gl.py draws the result. Units are dm, the face looks at -y, z is up.
"""
import math

import numpy as np

TAU = 2 * np.pi
HEADS = [("goblin", "도깨비"), ("raccoon", "너구리"), ("machine", "기계 로봇"), ("glow", "빛 얼굴")]
NAMES = [h[0] for h in HEADS]


def sm(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rgb(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


class Values(dict):
    """Face values by name, 0 when missing. _L is the person's own left, picture right."""
    def __missing__(self, k):
        return 0.0

    def lr(self, n, left):
        return self[n + "_L"] * left + self[n + "_R"] * (1 - left)


# ---------------------------------------------------------------- shared by every head
def mouth_line(v, u, sn, jaw=0, g=1.0):
    """How each point of the lip line moves. u: -1..1 along the mouth, sn > 0 upper lip, < 0 lower lip."""
    left = sm(-.35, .35, u)
    up, lo, k = np.maximum(sn, 0) ** .8, np.maximum(-sn, 0) ** .8, np.abs(u) ** 1.6
    smile, frown, stretch, dimple = (v.lr(n, left) for n in ("mouthSmile", "mouthFrown", "mouthStretch", "mouthDimple"))
    raised, lowered = v.lr("mouthUpperUp", left), v.lr("mouthLowerDown", left)
    pucker, funnel, j = v["mouthPucker"], v["mouthFunnel"], v["jawOpen"]
    dx = u * (.30 * smile + .26 * stretch + .13 * dimple + .05 * frown - .52 * pucker - .34 * funnel - .10 * j * (1 - smile))
    dy = k * (.42 * smile - .38 * frown - .12 * stretch + .24 * pucker) - (1 - k) * (.07 * smile - .08 * frown)
    dy = dy + up * (.32 * raised + .12 * funnel + .06 * j) - lo * (.34 * lowered + .14 * funnel)
    dy = dy + (1 - 1.5 * k) * (.16 * v["mouthShrugLower"] + .08 * v["mouthShrugUpper"])
    dx = dx + .38 * (v["mouthLeft"] - v["mouthRight"])
    if jaw:
        dy = dy - lo * j * (1 - .8 * v["mouthClose"]) * jaw
        dx = dx + lo * .22 * (v["jawLeft"] - v["jawRight"])
    return dx * g, dy * g


def brow_move(v, t, side):
    """t: 0 at the nose .. 1 at the temple."""
    s = "_L" if side > 0 else "_R"
    inner, outer, down = v["browInnerUp"], v["browOuterUp" + s], v["browDown" + s]
    dz = inner * (1 - t) ** 1.1 * .34 + outer * (.05 + t ** .8 * .30) - down * (.30 * (1 - t) + .08 * t)
    return -side * (down * .10 * (1 - t) - inner * .02), dz


def grid_normals(p, closed):
    du = np.roll(p, -1, 1) - np.roll(p, 1, 1)
    if not closed:
        du[:, 0], du[:, -1] = p[:, 1] - p[:, 0], p[:, -1] - p[:, -2]
    dv = np.empty_like(p)
    dv[1:-1] = p[2:] - p[:-2]
    dv[0], dv[-1] = p[1] - p[0], p[-1] - p[-2]
    n = np.cross(dv, du)
    for r, near in ((0, 1), (-1, -2)):                  # a row shrunk to a point has no direction of its own
        if np.abs(du[r]).max() < 1e-6:
            n[r] = unit(n[near]).mean(0)
    return unit(n)


def sweep(path, r1, r2, nrm, k=16, n=2.3):
    """Tube along a path; r1 across, r2 along the outward direction nrm."""
    t = unit(np.gradient(path, axis=0))
    nn = unit(nrm - (nrm * t).sum(1, keepdims=True) * t)
    b = np.cross(t, nn)
    a = np.arange(k) / k * TAU
    ca, sa = (np.sign(f(a)) * np.abs(f(a)) ** (2 / n) for f in (np.cos, np.sin))
    return path[:, None] + b[:, None] * (np.asarray(r1)[:, None] * ca)[..., None] + nn[:, None] * (np.asarray(r2)[:, None] * sa)[..., None]


def lathe(prof, c, axis, seg=48):
    ax = unit(np.array(axis, float))
    x = np.array([1., 0, 0]) if abs(ax[0]) < .9 else np.array([0, 1., 0])
    x = unit(x - ax * (x @ ax)); y = np.cross(ax, x)
    th, prof = np.arange(seg) / seg * TAU, np.array(prof, float)
    return np.array(c, float) + prof[:, 1][:, None, None] * ax + (prof[:, :1] * np.cos(th))[..., None] * x + (prof[:, :1] * np.sin(th))[..., None] * y


def disc(r, h, b=.05, k=5):
    a = np.linspace(0, np.pi / 2, k)
    return [(r * .02, -h / 2)] + [(r - b + b * math.sin(t), -h / 2 + b - b * math.cos(t)) for t in a] + \
           [(r - b + b * math.cos(t), h / 2 - b + b * math.sin(t)) for t in a] + [(r * .02, h / 2)]


def torus(c, axis, R, r, sx=1, sy=1, flat=1, seg=72, k=16, n=2, puff=None):
    ax = unit(np.array(axis, float))
    x = np.array([1., 0, 0]) if abs(ax[0]) < .9 else np.array([0, 1., 0])
    x = unit(x - ax * (x @ ax)); y = np.cross(ax, x)
    a, th = np.arange(k + 1) / k * TAU, np.arange(seg) / seg * TAU
    q, h = (r * np.sign(f(a)) * np.abs(f(a)) ** (2 / n) for f in (np.cos, np.sin))
    core = np.array(c, float) + (np.cos(th) * R * sx)[:, None] * x + (np.sin(th) * R * sy)[:, None] * y
    out = np.cos(th)[:, None] * x + np.sin(th)[:, None] * y
    d = q[:, None, None] * out + (h * flat)[:, None, None] * ax
    if puff:                                            # blown-up cushions along the ring
        d = d * (1 - puff[1] + puff[1] * 1.35 * np.abs(np.sin(puff[0] * th / 2)) ** .45)[None, :, None]
    return core + d


def blob(c, r, n=2.0, rings=28, seg=40, turn=None, warp=None):
    el, az = np.linspace(-np.pi / 2 + .01, np.pi / 2 - .01, rings)[:, None], np.arange(seg) / seg * TAU
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.broadcast_to(np.sin(el), (rings, seg))], -1)
    p = d * (np.abs(d / np.array(r)) ** n).sum(-1, keepdims=True) ** (-1 / n)
    if warp:
        p = warp(p)
    if turn is not None:
        p = p @ turn.T
    return p + np.array(c, float)


def about_y(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ---------------------------------------------------------------- the pieces
class Face:
    """One grid around the whole head whose rings start at the lips (the slit is ring 0), so the mouth
    can open anywhere along it. Skin slides over the skull; the jaw part turns about its hinge."""
    def __init__(self, g, seg=176, step=.03, last=2.95):
        self.g, self.seg = g, seg
        a = g["mouth_pitch"]
        self.F, self.X, self.U = np.array([0, -math.cos(a), -math.sin(a)]), np.array([1., 0, 0]), np.array([0, -math.sin(a), math.cos(a)])
        self.rho = np.r_[0, .012, .028, .045, .064, .085, .105, .125, np.arange(.147, .62, .021), np.arange(.62, last, step)]
        self.th = np.arange(seg) / seg * TAU
        self.sn, self.cs = np.sin(self.th), np.cos(self.th)
        s = np.arcsinh(self.rho / g["c"])
        self.x, self.y = g["c"] * np.cosh(s)[:, None] * self.cs, self.rho[:, None] * self.sn
        self.R = np.broadcast_to(self.rho[:, None], self.x.shape)
        self.p0 = self.now = self.surf(self.x, self.y)
        self.n0, self.sign = -grid_normals(self.p0, True), -1.
        self.n0[0] = self.n0[1]
        if (self.n0[len(self.rho) // 3] * (self.p0[len(self.rho) // 3] - np.array(g["C"]))).sum(-1).mean() < 0:
            self.n0, self.sign = -self.n0, 1.
        self.lo = np.maximum(-self.sn, 0) ** .7
        self.jaw_w = g["jaw_w"](self) if "jaw_w" in g else self.lo[None] * (1 - sm(1.35, 2.3, self.R))
        self.nin = 9
        self._table()
        self._masks()

    def surf(self, x, y):
        g = self.g
        a = np.hypot(x, y) + 1e-9
        d = np.cos(a)[..., None] * self.F + (np.sin(a) / a)[..., None] * (x[..., None] * self.X + y[..., None] * self.U)
        ax, n = g["ax"], g["n"]
        az = np.where(d[..., 2] > 0, ax[2], g["azd"])
        wx = ax[0] * (1 - g["pear"] * d[..., 2])
        r = (np.abs(d[..., 0] / wx) ** n + np.abs(d[..., 1] / ax[1]) ** n + np.abs(d[..., 2] / az) ** n) ** (-1 / n)
        p = r[..., None] * d
        q, fr = p.copy(), sm(.35, -.35, d[..., 1])
        for cx, cz, sx, sz, vec in g["feats"]:
            for sg in ((1, -1) if cx else (1,)):
                w = np.exp(-((p[..., 0] - sg * cx) / sx) ** 2 - ((p[..., 2] - cz) / sz) ** 2) * fr
                q += w[..., None] * np.array([vec[0] * sg, vec[1], vec[2]])
        return q

    def _table(self):
        """front(x, z): depth and normal of the resting face, looked up from a small picture of it."""
        self.tx, self.tz, h = -1.6, -1.8, .02
        w, hh = 161, 181
        acc, wt = np.zeros((hh, w, 4)), np.zeros((hh, w, 1))
        m = (self.p0[..., 1] < .3) & (self.n0[..., 1] < -.05)
        p, n = self.p0[m], self.n0[m]
        i, j = np.round((p[:, 0] - self.tx) / h).astype(int), np.round((p[:, 2] - self.tz) / h).astype(int)
        ok = (i >= 0) & (i < w) & (j >= 0) & (j < hh)
        np.add.at(acc, (j[ok], i[ok]), np.c_[p[ok, 1], n[ok]]); np.add.at(wt, (j[ok], i[ok]), 1.)
        for _ in range(60):                             # spread into the gaps
            if (wt > 0).all():
                break
            a, b = np.zeros_like(acc), np.zeros_like(wt)
            v = np.where(wt > 0, acc / np.maximum(wt, 1), 0); f = (wt > 0).astype(float)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    a += np.roll(v * f, (dy, dx), (0, 1)); b += np.roll(f, (dy, dx), (0, 1))
            new = (wt == 0) & (b > 0)
            acc = np.where(new, a / np.maximum(b, 1), np.where(wt > 0, v, 0)); wt = np.where((wt > 0) | new, 1., 0.)
        self.tab, self.th_ = acc / np.maximum(wt, 1), h

    def front(self, x, z):
        fx = np.clip((np.atleast_1d(x) - self.tx) / self.th_, 0, 158.99); fz = np.clip((np.atleast_1d(z) - self.tz) / self.th_, 0, 178.99)
        i, j = fx.astype(int), fz.astype(int); a, b = (fx - i)[:, None], (fz - j)[:, None]; T = self.tab
        r = (T[j, i] * (1 - a) + T[j, i + 1] * a) * (1 - b) + (T[j + 1, i] * (1 - a) + T[j + 1, i + 1] * a) * b
        r[:, 1:] = unit(r[:, 1:])
        return r

    def _masks(self):
        g, px, pz = self.g, self.p0[..., 0], self.p0[..., 2]
        facing = sm(.2, -.4, self.n0[..., 1])
        spot = lambda cx, cz, sx, sz: np.exp(-((px - cx) / sx) ** 2 - ((pz - cz) / sz) ** 2) * facing
        (cx, cz), ((b0, b1), bz) = g["cheek"], g["brow"]
        self.m = {}
        for sd, s in ((1, "_L"), (-1, "_R")):
            self.m[s] = dict(
                t=np.clip((px * sd - b0) / (b1 - b0), 0, 1),
                brow=np.exp(-((pz - bz + .02) / .26) ** 2) * sm(-.06, .08, px * sd) * sm(b1 + .40, b1 - .05, px * sd) * facing,
                lift=spot(sd * cx, cz, .36, .3), cheek=spot(sd * cx, cz, .34, .27), puff=spot(sd * cx * 1.08, cz - .34, .46, .40),
                nose=spot(sd * .20, g["nose_z"] + .05, .17, .2))
        self.fall = np.exp(-(self.R / g.get("fall", .42)) ** 1.5)
        self.near = np.exp(-(self.R / .22) ** 2)
        self.left = sm(-.35, .35, self.cs)[None]
        self.wide = (.35 + .65 * np.abs(self.sn) ** .6)[None]
        self.fixed = -.05 * np.exp(-(self.R / .02) ** 2) + (g["ridge"](self) if "ridge" in g else 0)

    def deform(self, v):
        g, c, R = self.g, self.g["c"], self.g["ax"][1]
        dx, dy = mouth_line(v, self.cs[None], self.sn[None], 0, g.get("mg", 1))
        x, y, out = self.x + dx * c * self.fall, self.y + dy * c * self.fall, self.fixed
        for sd, s in ((1, "_L"), (-1, "_R")):
            m, down = self.m[s], v["browDown" + s]
            bx, bz = brow_move(v, m["t"], sd)
            y = y + m["brow"] * bz * .62 / R + m["lift"] * (v["cheekSquint" + s] + .5 * v["mouthSmile" + s]) * .07
            x = x + m["brow"] * bx * .8 / R
            out = out + m["brow"] * (1 - m["t"]) * down * .07 + m["puff"] * v["cheekPuff"] * .52 * g.get("puff", 1)
            out = out + m["cheek"] * (v["cheekSquint" + s] + .55 * v["mouthSmile" + s]) * .17 * g.get("chub", 1)
        p = self.surf(x, y)
        pk = v["mouthPucker"]
        roll = np.where(self.sn > 0, v["mouthRollUpper"], v["mouthRollLower"])[None]
        thick = np.clip(1 - .75 * roll - .35 * v.lr("mouthPress", self.left) - .25 * v.lr("mouthSmile", self.left) - .25 * v.lr("mouthStretch", self.left) + pk, .12, 2.2)
        lh, lw, l0 = g["lip"]
        out = out + np.exp(-((self.R - l0 * (1 + .5 * pk)) / (lw * (1 + .9 * pk))) ** 2) * lh * thick * self.wide
        out = out + (.34 * pk + .20 * v["mouthFunnel"]) * self.near * g.get("prot", 1)
        for s in ("_L", "_R"):
            if v["noseSneer" + s] > 0:
                p = p + (self.m[s]["nose"] * v["noseSneer" + s] * .09)[..., None] * np.array([0, -.35, 1.])
        p = p + out[..., None] * self.n0
        w = self.jaw_w
        p = self.hinge(p, v["jawOpen"] * g["jaw"] * (1 - .75 * v["mouthClose"] * self.near) * w)
        p[..., 0] += w * .16 * (v["jawLeft"] - v["jawRight"]); p[..., 1] -= w * .12 * v["jawForward"]
        self.now = p
        lip, bag = p[0], []
        for i in range(self.nin, 0, -1):                # inside of the mouth
            t = i / self.nin; q = lip.copy()
            q[:, 1] += .9 * t ** 1.2
            q[:, 2] += np.sign(self.sn) * np.abs(self.sn) ** .6 * .24 * sm(0, .7, t) * g.get("bag", 1)
            q[:, 0] = lip[:, 0] * (1 - .3 * t)
            bag.append(q)
        return np.concatenate([np.array(bag), p])

    def hinge(self, p, ang):
        hy, hz = self.g["hinge"]
        ang = np.broadcast_to(ang, p.shape[:-1])
        c, s, y, z, q = np.cos(ang), np.sin(ang), p[..., 1] - hy, p[..., 2] - hz, p.copy()
        q[..., 1], q[..., 2] = hy + c * y - s * z, hz + s * y + c * z
        return q


class Lids:
    """Eyeball and both lids. Lid edges are given as heights on the ball (degrees)."""
    PROFILE = [(1.012, 9), (1.012, 3), (1.02, .4), (1.06, -1.6), (1.09, -.6)]

    def __init__(self, side, c, r, iris, pupil, sc=(1, .82, 1), rest=(38, -37), lash=4.5):
        self.sd, self.s, self.c, self.r, self.sc, self.rest, self.lash = side, "_L" if side > 0 else "_R", np.array(c, float), r, np.array(sc), rest, lash
        self.el = np.radians(np.r_[0, pupil * .6, pupil * .99, pupil * 1.03, iris * .75, iris * .93, iris * .955, iris * 1.04, iris * 1.07, np.linspace(iris * 1.3, 140, 12)])
        th = np.arange(40) / 40 * TAU
        sn, cs = np.sin(self.el)[:, None], np.cos(self.el)[:, None]
        self.d = np.stack([sn * np.cos(th), -np.broadcast_to(cs, (len(self.el), 40)), sn * np.sin(th)], -1)
        self.az = np.radians(np.linspace(-98, 98, 41))
        k = np.maximum(np.cos(self.az * .92), 0)
        self.arch, self.soft = k ** .55, k ** 1.1

    def ball(self, v):
        s = self.s
        yaw = math.radians(30) * (v["eyeLookOut" + s] - v["eyeLookIn" + s]) * self.sd
        pitch = math.radians(24) * (v["eyeLookUp" + s] - v["eyeLookDown" + s])
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        x, y, z = self.d[..., 0], self.d[..., 1], self.d[..., 2]
        y, z = y * cp + z * sp, -y * sp + z * cp
        return self.c + np.stack([x * cy - y * sy, x * sy + y * cy, z], -1) * self.sc * self.r

    def edges(self, v):
        s = self.s
        blink, sq, wide, down, inner = np.clip(v["eyeBlink" + s], 0, 1), v["eyeSquint" + s], v["eyeWide" + s], v["browDown" + s], v["browInnerUp"]
        cheek = np.clip(v["cheekSquint" + s] + .45 * v["mouthSmile" + s], 0, 1.2)
        nose = .5 - .5 * np.sin(self.az) * self.sd      # 1 on the nose side
        sad = inner * (1 - v["browOuterUp" + s]) * (1 - wide)
        base = -4 + 3 * (1 - 2 * nose) - 7 * min(cheek, 1) * np.abs(np.sin(self.az))
        top = self.rest[0] + 24 * wide - 9 * sq - 15 * v["eyeLookDown" + s] + 9 * v["eyeLookUp" + s] - 1.5 * cheek
        low = self.rest[1] - 7 * wide + 15 * sq + 21 * cheek - 6 * v["eyeLookDown" + s]
        up = base + (top - base) * self.arch - (30 * down * nose + 16 * sad * (1 - nose) - 8 * sad * nose) * self.arch
        lo = base + (low - base) * self.arch
        h = float(sm(.25, .8, cheek))                   # closed eyes curve up when smiling
        shut = base + ((1 - h) * -22 + h * 30 - base) * self.soft
        lo = lo * (1 - blink) + shut * blink
        return np.maximum(up * (1 - blink) + shut * blink, lo + .5) - 2.5 * blink, lo      # closed lids overlap a little

    def lid(self, e, sg):
        rows = [(r, e + sg * d) for r, d in self.PROFILE] + [(1.10, e + sg * self.lash)]
        rows += [(1.10, (e + sg * self.lash) * (1 - t) + sg * 104 * t) for t in (.004, .15, .32, .5, .68, .85, 1.)]
        el = np.radians([r[1] for r in rows]); rr = np.array([r[0] for r in rows])[:, None, None]
        return np.stack([np.cos(el) * np.sin(self.az), -np.cos(el) * np.cos(self.az), np.sin(el)], -1) * self.sc * self.r * rr + self.c


class Brow:
    def __init__(self, side, face, x, z, arch, h, th, lift, n=2.3, taper=(.55, .35), rigid=False, gain=1.0, tilt=0):
        self.__dict__.update(sd=side, f=face, x=x, z=z, arch=arch, h=h, th=th, lift=lift, n=n, rigid=rigid, gain=gain, tilt=tilt)
        self.t = t = np.linspace(0, 1, 22)
        self.env = np.maximum(np.sqrt(np.clip(1 - (2 * t - 1) ** 6, 0, 1)), .04) * (taper[0] + (1 - taper[0]) * np.sin(np.pi * np.clip(t * .9 + .15, 0, 1))) * (1 - taper[1] * t)

    def __call__(self, v):
        t, sd = self.t, self.sd
        dx, dz = brow_move(v, t, sd)
        if self.rigid:                                  # a metal bar tilts, it does not bend
            a, b = np.interp([.15, .9], t, dz); dz = a + (b - a) * (t - .15) / .75; dx = np.full_like(dx, dx.mean())
        x = sd * (self.x[0] + (self.x[1] - self.x[0]) * t) + dx * self.gain
        z = self.z + self.arch * (np.sin(np.pi * t) - .3 * t) + self.tilt * t + dz * self.gain
        r = self.f.front(x, z); self.nn = r[:, 1:]
        self.p = np.c_[x, r[:, 0], z] + self.nn * (self.lift + .05 * v["browDown" + ("_L" if sd > 0 else "_R")])
        return sweep(self.p, self.h * self.env, self.th * self.env, self.nn, 16, self.n)


class BrowHair:
    def __init__(self, brow, n, color, length, seed):
        g = np.random.default_rng(seed); self.b = brow
        self.t, self.a = g.random(n) * .96 + .01, g.random(n) * np.pi * 1.2 - np.pi * .1
        self.j, self.len = g.normal(size=(n, 3)) * .16, length * (.7 + .6 * g.random(n)) * (1 - .35 * self.t)
        self.env = np.interp(self.t, brow.t, brow.env)[:, None]
        self.col = rgb(color) * (.75 + .5 * g.random((n, 1)))

    def __call__(self):
        b = self.b
        at = lambda A: np.stack([np.interp(self.t, b.t, A[:, i]) for i in range(3)], 1)
        p, n, tg = at(b.p), at(b.nn), unit(at(np.gradient(b.p, axis=0)))
        up = unit(np.cross(tg, n) * -b.sd)
        r = up * np.cos(self.a)[:, None] * b.h * self.env + n * np.sin(self.a)[:, None] * b.th * self.env
        d = unit(unit(r) * .25 + tg * .75 + up * .18 + self.j)
        return p + r * .9, d, d + tg * .4 + np.array([0, 0, -.10]), self.len * (.45 + .55 * self.env[:, 0])


# ---------------------------------------------------------------- a head = parts + hair
class Head:
    """Collects the pieces into flat arrays. A piece is a grid of points; moving ones give a function."""
    def __init__(self):
        self.mats, self.parts, self.tri, self.count, self.F = [], [], [], 0, None
        self.fur, self.brow_hair, self.still_hair, self.emit = [], [], [], None

    def mat(self, color="#ffffff", rough=.45, metal=0, coat=0, soft=0, glow=0):
        """soft: light bleeding round the shape (skin); glow: shines by itself."""
        self.mats.append(dict(color=rgb(color), rough=rough, metal=metal, coat=coat, soft=soft, glow=glow))
        return len(self.mats) - 1

    def add(self, shape, mat, closed=True, rows=None, col=None, cap=True, ao=1.0):
        """shape: grid or function of the values. rows: material per row of the grid or per cell (-1 leaves it
        out), col: per-point colour, ao: how much of the surrounding light gets there."""
        p = shape(Values()) if callable(shape) else shape
        nr, ns = p.shape[:2]
        i, j = np.arange(nr - 1)[:, None] * ns, np.arange(ns if closed else ns - 1)[None]
        k = (j + 1) % ns
        t = np.stack([i + j, i + k, i + ns + k, i + j, i + ns + k, i + ns + j], -1)
        off = self.count
        if rows is None or np.ndim(rows) == 1:          # every material gets its own points, so edges stay sharp
            m = np.full(nr - 1, mat) if rows is None else np.asarray(rows)
            self.tri.append((t + off, np.broadcast_to(m[:, None], (nr - 1, t.shape[1]))))
        else:
            self.tri.append((t + off, np.asarray(rows)))
        if cap and closed:
            for r in (0, nr - 1):
                c = np.arange(1, ns - 1)
                self.tri.append(((off + r * ns + np.stack([0 * c, c, c + 1], -1))[None], np.full((1, 1), m[0 if r == 0 else -1] if rows is None or np.ndim(rows) == 1 else mat)))
        self.parts.append(dict(at=off, shape=(nr, ns), closed=closed, f=shape if callable(shape) else None, p=p, col=col, ao=ao))
        self.count += nr * ns
        return self.parts[-1]

    def finish(self):
        self.pos, self.nor = np.zeros((self.count, 3), "f4"), np.zeros((self.count, 3), "f4")
        self.col, self.ao = np.full((self.count, 3), -1, "f4"), np.ones(self.count, "f4")
        for q in self.parts:
            s = slice(q["at"], q["at"] + q["shape"][0] * q["shape"][1])
            self.pos[s], self.nor[s] = q["p"].reshape(-1, 3), grid_normals(q["p"], q["closed"]).reshape(-1, 3)
            self.ao[s] = np.broadcast_to(q["ao"], q["shape"]).ravel()
            if q["col"] is not None:
                self.col[s] = q["col"].reshape(-1, 3)
        by = [[] for _ in self.mats]
        for t, m in self.tri:
            t = t.reshape(t.shape[0], t.shape[1], -1)
            m = np.broadcast_to(m, t.shape[:2])
            for x in np.unique(m[m >= 0]):
                by[x].append(t[m == x].ravel())
        self.runs, n = [], 0
        for i, x in enumerate(by):
            k = sum(map(len, x))
            if k:
                self.runs.append((i, n, k)); n += k
        self.index = np.concatenate([a for x in by for a in x]).astype("u4")
        self.update(Values())
        return self

    def update(self, v):
        for q in self.parts:
            if q["f"] is not None:
                p = q["f"](v); n = p.shape[0] * p.shape[1]
                self.pos[q["at"]:q["at"] + n] = p.reshape(-1, 3)
                self.nor[q["at"]:q["at"] + n] = grid_normals(p, q["closed"]).reshape(-1, 3)
        if self.emit:
            self.emit(v)

    def face_out(self, rows):
        """Normals of the face grid, pointing away from the head."""
        return self.nor[rows] * self.F.sign

    # ---- helpers used by the skin heads
    def on_jaw(self, p):
        F = self.F

        def f(v):
            q = F.hinge(p, v["jawOpen"] * F.g["jaw"])
            q[..., 0] += .16 * (v["jawLeft"] - v["jawRight"]); q[..., 1] -= .12 * v["jawForward"]
            return q
        return f

    def nose(self, shapes, mats, amp=.10):
        for c, m in zip(shapes, mats):
            mid = c.reshape(-1, 3).mean(0)

            def f(v, c=c, mid=mid):
                n = (v["noseSneer_L"] + v["noseSneer_R"]) / 2
                up = .35 * (v["mouthUpperUp_L"] + v["mouthUpperUp_R"]); q = c.copy()
                q[..., 0] = q[..., 0] * (1 + .14 * n - .05 * v["mouthPucker"]) + .10 * (v["mouthLeft"] - v["mouthRight"])
                q[..., 2] = mid[2] + (q[..., 2] - mid[2]) * (1 - .10 * n) + amp * n + .04 * up
                q[..., 1] -= .03 * n
                return q
            self.add(f, m)

    def teeth(self, mat, up, w, h, y0, depth=.24, th=.07):
        F = self.F; t = np.linspace(-1, 1, 30)
        p = F.surf((t * F.g["c"] * w)[None], np.full((1, 30), y0))[0]; p[:, 1] += depth
        hh, sg = h * (1 - .85 * np.abs(t) ** 3.5), 1 if up else -1
        g = []
        for a, b in ((0, -.5), (.6, -.5), (.9, -.42), (1, -.2), (1, .2), (.9, .5), (0, .5)):
            q = p.copy(); q[:, 2] += sg * (.10 - a * hh); q[:, 1] += b * th * 2; g.append(q)
        g = np.array(g).transpose(1, 0, 2)
        self.add(g if up else self.on_jaw(g), mat, ao=.62)

    def mouth_inside(self, tooth, tongue, uph, lowh, tz=0):
        F = self.F
        self.tooth = self.mat(tooth, .25, coat=.6)
        self.teeth(self.tooth, True, .86, uph, .02); self.teeth(self.tooth, False, .8, lowh, -.05)
        p = F.surf(np.array([[0.]]), np.array([[-.12]]))[0, 0]
        self.add(self.on_jaw(blob((p[0], p[1] + .58, p[2] - .05 + tz), (F.g["c"] * .85, .36, .11), 2.2, 16, 28)), self.mat(tongue, .6, soft=.3), ao=.40)

    def eyes(self, x, y, z, r, iris, size, pupil, lid, edge, **k):
        white, ir, pu, ld, ed = self.mat("#f6f1e6", .12, coat=1), self.mat(iris, .15, coat=1), self.mat("#050506", .25, coat=.25), self.mat(*lid), self.mat(edge, .5)
        shine = self.mat("#ffffff", .3, glow=1)
        for sd in (1, -1):
            e = Lids(sd, (sd * x, y(sd), z), r, size, pupil, **k)
            n = len(e.el) - 1
            self.add(e.ball, white, rows=[pu] * 3 + [ir] * 3 + [pu] * 2 + [white] * (n - 8), cap=False,
                     ao=np.where(e.el < e.el[3], .06, 1.)[:, None] * (1 - .5 * sm(.05, .75, e.d[..., 2])))     # black pupil, shade under the lid
            self.add(blob(e.c + unit(np.array([-.30, -1, .34])) * e.sc * r * 1.01, (.034, .014, .040), rings=8, seg=14), shine)
            self.add(lambda v, e=e: e.lid(e.edges(v)[0], 1), ld, closed=False, rows=[ed] * 6 + [ld] * 6)
            self.add(lambda v, e=e: e.lid(e.edges(v)[1], -1), ld, closed=False, rows=[ed] * 6 + [ld] * 6)

    def skin(self, F, mat, inner, col, rows=None):
        self.F = F; c = col(F)
        ins = rgb("#4a1018") * np.linspace(.25, 1, F.nin)[:, None, None] * np.ones((F.nin, F.seg, 3))
        r = np.full(F.nin + len(F.rho) - 1, mat); r[:F.nin] = inner
        if rows is not None:
            r = np.broadcast_to(r[:, None], (len(r), F.seg)).copy(); r[F.nin:] = rows
        dark = np.r_[np.linspace(.06, .45, F.nin), np.ones(len(F.rho))][:, None]
        self.add(F.deform, mat, rows=r, col=np.concatenate([ins, c]), ao=dark); self.skin_col = c


class Mixer:
    def __init__(self, base, shape):
        self.c = np.broadcast_to(rgb(base), shape).copy()

    def __call__(self, w, color, a=1):
        w = np.clip(w * a, 0, 1)[..., None]
        self.c = self.c * (1 - w) + rgb(color) * w


def fur(head, n, length, color, mask, lay, rad, curl, seed):
    """Hairs rooted in the face grid. Which cell and where in it; the graphics card does the rest."""
    F, g = head.F, np.random.default_rng(seed)
    P, N = F.p0, F.n0
    area = np.linalg.norm(np.cross(P[1:] - P[:-1], np.roll(P, -1, 1)[:-1] - P[:-1]), axis=-1); area[:6] = 0
    w = (area * mask(P[:-1], N[:-1])).ravel()
    r, a = np.divmod(g.choice(len(w), n, p=w / w.sum()), F.seg)
    u = g.random((n, 2)); b = (a + 1) % F.seg
    at = lambda G: (G[r, a] * (1 - u[:, 1:]) + G[r, b] * u[:, 1:]) * (1 - u[:, :1]) + (G[r + 1, a] * (1 - u[:, 1:]) + G[r + 1, b] * u[:, 1:]) * u[:, :1]
    p, nn = at(P), at(N)
    col = (at(head.skin_col) if color is None else rgb(color)) * (.82 + .36 * g.random((n, 1)))
    head.fur.append(dict(n=n, lay=lay, rad=rad, data=np.c_[r + u[:, 0], a + u[:, 1], length(p, nn) * (.75 + .5 * g.random(n)), .7 + .6 * g.random(n),
                                                          g.normal(size=(n, 3)) * curl, col].astype("f4")))


def ball_hair(c, r, n, colf, d0, d1, length, rad, seed, turn=np.eye(3), keep=None):
    """Hair on a ball that does not change shape (ears, topknot)."""
    g = np.random.default_rng(seed); d = unit(g.normal(size=(n, 3)))
    if keep:
        d = d[keep(d)]
    f = unit(d0(d) @ turn.T + g.normal(size=d.shape) * .13)
    return dict(p=(d * np.array(r)) @ turn.T + np.array(c), d0=f, d1=d1(d, f), len=length * (.6 + .6 * g.random(len(d))),
                col=colf(d) * (.75 + .5 * g.random((len(d), 1))), rad=rad)


# ---------------------------------------------------------------- the four heads
def goblin():
    h = Head()
    F = Face(dict(C=(0, 0, 0), ax=(1.42, 1.30, 1.50), azd=1.5, n=2.4, pear=.16, mouth_pitch=.60, c=.46, lip=(.075, .05, .055), jaw=math.radians(25),
                  hinge=(.45, -.15), cheek=(.80, -.22), nose_z=-.12, brow=((.13, 1.02), .80), chub=1.15, feats=[
                      (0, -.10, .26, .30, (0, -.20, 0)), (0, .15, .17, .35, (0, -.10, 0)), (.50, .34, .36, .32, (0, .20, 0)), (.50, .80, .52, .17, (0, -.16, 0)),
                      (.82, -.22, .32, .28, (.05, -.13, 0)), (0, -1.22, .55, .30, (0, -.24, -.10)), (0, -.80, .75, .3, (0, -.10, 0))]))

    def col(F):
        x, z, fr = np.abs(F.p0[..., 0]), F.p0[..., 2], sm(.3, -.4, F.n0[..., 1]); m = Mixer("#58a596", F.p0.shape)
        m(np.exp(-(x / .36) ** 2 - ((z + .2) / .26) ** 2) * fr, "#e8788c", .42)
        m(np.exp(-(((x - .84) / .27) ** 2 + ((z + .24) / .21) ** 2) ** 1.4) * fr, "#e8788c", .62)
        m(sm(.2, 1.2, z) * .5 + (1 - fr) * .35, "#2f6f6d", .7); m(np.exp(-((x - .5) / .42) ** 2 - ((z - .36) / .36) ** 2) * fr, "#2f6f6d", .45)
        m(np.clip(1.25 - F.R / .085, 0, 1), "#a4554f", .85)
        return m.c
    h.skin(F, h.mat(rough=.42, coat=.12, soft=.5), h.mat("#5a1420", .5), col)
    h.mouth_inside("#f3ead6", "#c2525a", .17, .13)
    h.eyes(.50, lambda s: -1.02, .36, .37, "#e09a2b", 27, 13, ("#4a9285", .42, 0, .1, .5), "#1f3b3c", rest=(38, -37))
    dark = h.mat("#24150f", .8)
    for sd in (1, -1):
        b = Brow(sd, F, (.15, .98), .80, .11, .12, .10, .06, gain=.88, tilt=-.05)
        h.add(b, dark); h.brow_hair.append(BrowHair(b, 2600, "#38231a", .26, 5 + sd))
        p = F.surf(np.array([[sd * .30]]), np.array([[-.085]]))[0, 0]; t = np.linspace(0, 1, 14); r = .075 * (1 - t ** 2.2) + .006
        h.add(h.on_jaw(sweep(np.c_[p[0] + sd * .05 * t, p[1] + .10 - .22 * np.sin(t * 1.9), p[2] - .06 + .34 * t], r, r, np.tile([0, -1., 0], (14, 1)), 14, 2)), h.tooth)

        def ear(P, sd=sd):
            P = P.copy(); x = P[..., 0] * sd
            P[..., 1] += .35 * x; P[..., 2] += .28 * np.clip(x, 0, None) ** 1.5; P[..., 2] *= 1 - .55 * sm(0, .62, x)
            return P
        h.add(blob((sd * 1.50, .18, .10), (.55, .16, .40), warp=ear), h.mat("#4f9a8c", .42, coat=.1, soft=.5))
        h.add(blob((sd * 1.50, .10, .10), (.40, .13, .26), warp=ear), h.mat("#c07a68", .42, coat=.1, soft=.5))
        t = np.linspace(0, 1, 28); r = (.20 * (1 - t ** 1.7) + .012) * (1 + .05 * np.cos(t * 38))
        h.add(sweep(np.c_[sd * (.72 + .20 * t), -.10 * np.sin(t * 2), 1.18 + .62 * t], r, r, np.tile([0, -1., 0], (28, 1)), 20, 2), h.mat("#e6cf9f", .4, coat=.3))
    y = F.front(0, -.12)[0, 0]; nm = h.mat("#d08a72", .38, coat=.25, soft=.5)

    def bulb(P):
        P = P.copy(); z = P[..., 2]; P[..., 0] *= 1.12 - .45 * sm(-.1, .38, z); P[..., 2] = z * np.where(z > 0, 1.25, 1)
        return P
    h.nose([blob((0, y - .10, -.14), (.36, .34, .29), 2.1, 32, 44, warp=bulb)] + [blob((sd * .30, y + .02, -.24), (.17, .20, .14)) for sd in (1, -1)], [nm] * 3)
    h.add(blob((0, .10, 1.56), (.30, .30, .24)), dark); h.add(torus((0, .10, 1.60), (0, -.1, 1), .24, .065), h.mat("#c8452f", .6)); h.add(blob((0, .10, 1.86), (.30, .30, .27)), dark)
    swirl = lambda d: np.cross(np.tile([0, 0, 1.], (len(d), 1)), d)
    h.still_hair.append(ball_hair((0, .10, 1.86), (.29, .29, .26), 6400, lambda d: rgb("#38231a"), lambda d: d * .35 + swirl(d) * .75 + np.array([0, 0, .35]),
                                  lambda d, f: f - .54 * d, .34, .009, 9, keep=lambda d: d[:, 2] > -.55))

    def beard(p, n):
        x, z = np.abs(p[..., 0]), p[..., 2]; r = F.rho[:-1, None]
        return np.maximum(sm(.36, .50, r) * sm(-.62, -.85, z + .18 * x) * sm(1.35, 1.1, p[..., 1] + 1.2), sm(1.02, 1.18, x) * sm(.1, -.1, z) * sm(.35, .1, np.abs(p[..., 1] + .05)))
    fur(h, 15000, lambda p, n: .30 + .30 * sm(.9, 0, np.abs(p[:, 0])), "#38231a", beard, .62, .0085, .20, 2)
    fur(h, 17000, lambda p, n: np.full(len(p), .42), "#38231a", lambda p, n: np.maximum(
        sm(1.12, 1.22, p[..., 2] + .30 * p[..., 1] + .05 * np.abs(p[..., 0])), sm(.10, .3, p[..., 1]) * sm(-1.3, -.9, p[..., 2])), .80, .009, .16, 3)
    return h.finish()


def raccoon():
    h = Head()
    F = Face(dict(C=(0, 0, 0), ax=(1.46, 1.22, 1.22), azd=1.22, n=2.15, pear=.10, mouth_pitch=.50, c=.40, lip=(.035, .04, .045), jaw=math.radians(27),
                  hinge=(.40, -.10), cheek=(.78, -.25), nose_z=-.14, brow=((.16, .92), .74), chub=1.25, prot=.9, mg=1.28, bag=.35, feats=[
                      (0, -.42, .50, .36, (0, -.50, 0)), (.22, -.42, .22, .22, (.02, -.10, 0)), (0, .05, .22, .4, (0, -.10, 0)), (.50, .24, .34, .32, (0, .16, 0)),
                      (.50, .70, .45, .2, (0, -.10, 0)), (.95, -.35, .35, .4, (.12, -.08, -.05)), (0, -.95, .5, .25, (0, -.12, 0))]))

    def col(F):
        x, z, fr = np.abs(F.p0[..., 0]), F.p0[..., 2], sm(.35, -.25, F.n0[..., 1]); m = Mixer("#b07a4a", F.p0.shape)
        m(1 - fr, "#8a5a36", .7); m(sm(.45, .95, z) * np.exp(-(x / .22) ** 2) * fr, "#8a5a36", .8)
        m(sm(.16, -.02, np.hypot(x / 1.25, (z + .42) / .95) - .42) * fr, "#f3e4c6"); m(sm(.10, -.02, np.hypot((x - 1.02) / .50, (z + .10) / .62) - .62) * fr, "#f3e4c6", .9)
        m(sm(-.78, -.95, z) * fr, "#f3e4c6", .9); m(np.exp(-(x / .20) ** 4) * sm(.55, .15, z) * sm(-.2, .05, z) * fr, "#f3e4c6", .9)
        m(sm(.10, -.05, np.hypot((x - .54) / .46, (z - .20 + .42 * np.maximum(x - .5, 0)) / .44) - .95) * fr, "#3d2820"); m(np.clip(1.6 - F.R / .05, 0, 1), "#4a2a26")
        return m.c
    h.skin(F, h.mat(rough=.7), h.mat("#7a2c34", .5), col)
    h.mouth_inside("#f3ead6", "#e0707a", .12, .09, .03)
    h.eyes(.50, lambda s: -.93, .24, .36, "#6b3d1e", 31, 17, ("#5a3c2e", .6), "#160d0b", sc=(1, .82, 1.04), rest=(48, -40), lash=3.6)
    y = F.front(0, -.20)[0, 0]
    for sd in (1, -1):
        b = Brow(sd, F, (.18, .86), .71, .10, .085, .07, .05, taper=(.6, .4), gain=.82, tilt=-.03)
        h.add(b, h.mat("#d9bf90", .8)); h.brow_hair.append(BrowHair(b, 1700, "#fbf0d6", .17, 5 + sd))
        R = about_y(sd * 30)
        h.add(blob((sd * .94, .12, 1.04), (.38, .16, .40), turn=R), h.mat("#7a4d30", .8)); h.add(blob((sd * .94, .01, 1.04), (.26, .10, .28), turn=R), h.mat("#e8c9a0", .8))
        inside = lambda d: ((d[:, 1] < -.35) & (np.hypot(d[:, 0], d[:, 2]) < .80))[:, None]
        h.still_hair.append(ball_hair((sd * .94, .12, 1.04), (.38, .16, .40), 5200, lambda d: np.where(inside(d), rgb("#e8cfa4"), rgb("#4a2e20")),
                                      lambda d: unit(d / np.array([.38, .16, .40])) * .45 + np.array([0, 0, .5]), lambda d, f: f, .16, .0065, 4, R))

    def snout(P):
        P = P.copy(); P[..., 0] *= 1 + .35 * sm(-.15, .12, P[..., 2])
        return P
    h.nose([blob((0, y - .02, -.20), (.235, .18, .165), 2.3, warp=snout)], [h.mat("#17110f", .22, coat=.7)], .09)

    def length(p, n):
        x, z, fr = np.abs(p[:, 0]), p[:, 2], sm(.35, -.3, n[:, 1])
        return .20 - .145 * np.maximum(np.exp(-(x / .55) ** 2 - ((z + .42) / .42) ** 2) * fr, .85 * np.exp(-((x - .52) / .45) ** 2 - ((z - .22) / .42) ** 2) * fr) \
            + .26 * sm(.95, 1.35, x) * sm(.45, -.1, z) + .10 * sm(-.7, -1.05, z)

    def where(p, n):
        q = np.broadcast_to(sm(.045, .075, F.rho[:-1])[:, None], p.shape[:2]).copy()
        for sd in (1, -1):
            q *= sm(.33, .38, np.sqrt((p[..., 0] - sd * .5) ** 2 + ((p[..., 1] + .93) / .9) ** 2 + (p[..., 2] - .24) ** 2))
        return q * (np.hypot(p[..., 0] / .25, (p[..., 2] + .2) / .16) > 1) * (.35 + .65 * sm(.9, -.2, p[..., 1]))
    fur(h, 62000, length, None, where, .72, .0062, .16, 2)
    return h.finish()


def machine():
    h, edge, split = Head(), .52, -.50

    def jaw_w(f):
        below = (f.p0[..., 2] < split + .02) * (f.p0[..., 1] < .62) * 1.; m = sm(edge - .16, edge, f.R)
        return f.lo[None] * (1 - m) + below * m

    def ridge(f):
        return .015 * np.cos((f.R - .16) / .075 * TAU) * sm(.14, .20, f.R) * sm(edge, edge - .06, f.R) - .035 * sm(.12, .2, f.R) * sm(edge + .02, edge - .03, f.R)
    F = Face(dict(C=(0, 0, 0), ax=(1.38, 1.22, 1.36), azd=1.42, n=3.6, pear=.05, mouth_pitch=.66, c=.44, lip=(.075, .045, .05), jaw=math.radians(22),
                  hinge=(.50, -.35), cheek=(.80, -.22), nose_z=-.1, brow=((.16, .92), .80), chub=0, puff=.12, fall=.26, jaw_w=jaw_w, ridge=ridge,
                  feats=[(0, -.66, .55, .36, (0, -.05, 0)), (0, -1.1, .6, .25, (0, -.10, 0))]), step=.018)

    def col(F):
        c = np.broadcast_to(rgb("#cf3f27"), F.p0.shape).copy(); c[F.p0[..., 2] < split] = rgb("#efe3cb"); c[F.R < edge] = rgb("#d9cbb0"); c[F.R < .085] = rgb("#7d2f22")
        c[(np.abs(F.p0[..., 2] - split) < .05) & (F.R > edge)] = rgb("#23272e")         # rubber lip along the seam
        return c
    shell, rubber, gap = h.mat(rough=.26, coat=.5), h.mat(rough=.55), h.mat("#0c0d10", .8)
    w = F.jaw_w; cell = np.stack([w[:-1], np.roll(w, -1, 1)[:-1], w[1:], np.roll(w, -1, 1)[1:]])
    rows = np.where(F.rho[:-1, None] < edge, rubber, shell) * np.ones((1, F.seg), int)
    rows[(np.ptp(cell, 0) > .6) & (F.rho[:-1, None] > edge - .02)] = gap
    seam = rows == gap; rows[seam] = -1
    h.skin(F, shell, h.mat("#141518", .6), col, rows)
    h.add(lambda v: F.now, gap, rows=np.where(seam, gap, -1), cap=False)         # what shows when the jaw drops
    h.mouth_inside("#dfe4ea", "#c2525a", .17, .13)
    steel, brass, dark, cream, yellow = h.mat("#3a424d", .35, .6, .2), h.mat("#b98a3e", .3, .9), h.mat("#23272e", .45, .2), h.mat("#f0e5cf", .3, coat=.5), h.mat("#f0b23c", .3, coat=.5)
    h.eyes(.50, lambda s: F.front(s * .50, .30)[0, 0] + .06, .30, .37, "#e39a24", 30, 15, ("#dc5a3e", .28, 0, .5), "#1b1d22", sc=(1, .80, 1), rest=(47, -42), lash=4)
    k = (1 - (abs(split + .03) / 1.42) ** 3.6) ** (1 / 3.6); ph = np.linspace(math.radians(-49), math.radians(229), 90); e = 2 / 3.6
    X, Y = (a * k * np.sign(f(ph)) * np.abs(f(ph)) ** e for a, f in ((1.38 * 1.0175, np.cos), (1.22, np.sin)))
    h.add(sweep(np.c_[X, Y, np.full(90, split + .03)] * [1.005, 1.005, 1], np.full(90, .075), np.full(90, .05), unit(np.c_[X / 1.38 ** 2, Y / 1.22 ** 2, 0 * X]), 12, 3), dark)
    for sd in (1, -1):
        s = "_L" if sd > 0 else "_R"
        h.add(torus((sd * .50, F.front(sd * .50, .30)[0, 0] + .02, .30), (0, 1, 0), .415, .07, flat=1.5, n=2.6), brass)
        b = Brow(sd, F, (.14, .96), .86, .02, .115, .095, .12, n=4, taper=(1, .12), rigid=True, gain=.80, tilt=-.02); h.add(b, steel)
        bolt = lathe(disc(.05, .05, .02, 4), (0, 0, 0), (0, 1, 0), 16)
        for t in (.2, .82):
            h.add(lambda v, b=b, t=t: bolt + [np.interp(t, b.t, b.p[:, i] + b.nn[:, i] * b.th) for i in range(3)], brass)
        for shape, m in ((lathe(disc(.24, .12), (0, 0, 0), (0, -1, 0)), yellow), (lathe(disc(.06, .05, .02, 4), (0, -.07, 0), (0, -1, 0), 16), brass)):
            def cheek(v, shape=shape, sd=sd, s=s, y=F.front(sd * .90, -.18)[0, 0]):
                k = v["cheekSquint" + s] * .6 + v["mouthSmile" + s] * .5
                return shape * (1 + .06 * k + .12 * v["cheekPuff"]) + [sd * (.90 + .02 * k), y - .03 - .07 * k - .14 * v["cheekPuff"], -.18 + .20 * k - .05 * v["mouthFrown" + s]]
            h.add(cheek, m)
        for prof, x, m in ((disc(.50, .46, .12), 1.50, dark), (disc(.36, .12), 1.75, cream), (disc(.12, .1, .03), 1.81, brass)):
            h.add(lathe(prof, (sd * x, .12, -.02), (1, 0, 0)), m)
        h.add(torus((sd * 1.70, .12, -.02), (1, 0, 0), .42, .05), yellow)
    h.add(lathe(disc(.34, .16), (0, .05, 1.42), (0, 0, 1)), dark)
    lamp = h.mat("#ffa51e", .12, coat=1, glow=.4)
    h.add(lathe([(.27, -.05)] + [(.27 * math.cos(t), .31 * math.sin(t)) for t in np.linspace(0, np.pi / 2 - .03, 14)], (0, .05, 1.52), (0, 0, 1)), lamp)
    h.emit = lambda v: h.mats[lamp].update(glow=.25 + .8 * min(1, v["jawOpen"] * 1.3))         # the lamp follows the voice
    h.add(lathe([(.60, -.25), (.60, .5)], (0, .40, -1.50), (0, 0, 1)), dark)
    for i in range(3):
        h.add(torus((0, .40, -1.38 - .12 * i), (0, 0, 1), .60, .06), dark)
    return h.finish()


def glow():
    h = Head()
    blue, white, screen, gold = h.mat("#4f9fe0", .24, coat=.7, soft=.3), h.mat("#fbeeda", .3, coat=.6, soft=.2), h.mat("#050608", .16), h.mat("#f2b233", .3, coat=.6)
    R, C, n = (1.22, .80, 1.08), np.array([0, -.42, .02]), 2.6
    on_screen = lambda x, z: C[1] - R[1] * np.clip(1 - np.abs((x - C[0]) / R[0]) ** n - np.abs((z - C[2]) / R[2]) ** n, 0, 1) ** (1 / n)
    h.add(blob(C, R, n, 50, 80), screen, ao=.35)
    light, amber, red, blush = h.mat("#ffe7ae", .5, glow=1), h.mat("#ffa424", .5, glow=1), h.mat("#ff5a6e", .5, glow=1), h.mat("#ff4f5e", .5, glow=.5)
    a = np.linspace(-1, 1, 33)
    oval = lambda p: np.maximum(1 - np.abs(a) ** p, 0) ** (1 / p)

    def patch(x, top, bot, off=.012, rows=9):
        t = np.linspace(0, 1, rows)[:, None]; z = bot * (1 - t) + top * t; x = np.broadcast_to(x, z.shape)
        return np.stack([x, on_screen(x, z) - off, z], -1)

    def eye(v, sd, s):
        b, wide, sq, down = np.clip(v["eyeBlink" + s], 0, 1), v["eyeWide" + s], v["eyeSquint" + s], v["browDown" + s]
        cheek = np.clip(v["cheekSquint" + s] + .45 * v["mouthSmile" + s], 0, 1.2); joy = float(sm(.25, .8, cheek))
        cx = sd * .46 + (v["eyeLookOut" + s] - v["eyeLookIn" + s]) * sd * .15; cz = .13 + (v["eyeLookUp" + s] - v["eyeLookDown" + s]) * .11
        w, hh = .235 * (1 + .12 * wide + .08 * b), .30 * (1 + .18 * wide)
        nose = .5 - .5 * a * sd; sad = v["browInnerUp"] * (1 - v["browOuterUp" + s]) * (1 - wide)
        top = np.minimum(hh * oval(2.6), hh * (1.02 - .35 * sq - 1.15 * down * nose - .75 * sad * (1 - nose)))
        bot = np.maximum(-hh * oval(2.6), hh * (-1.12 + .45 * sq + .95 * cheek * (1 - .25 * a * a))); bot = np.minimum(bot, top - .04)
        arch = (joy * .17 - (1 - joy) * .05) * (1 - a * a); th = .045 * oval(4) + .004
        return patch(cx + w * a, cz + top * (1 - b) + (arch + th - .02) * b, cz + bot * (1 - b) + (arch - th - .02) * b)

    def brow(v, sd, s):
        t = np.linspace(0, 1, 33); dx, dz = brow_move(v, t, sd); z = .575 + .06 * np.sin(np.pi * t) - .03 * t + dz * .62
        hh = (.062 - .018 * t) * np.maximum(1 - (2 * t - 1) ** 8, 0) ** .5 + .002
        return patch(sd * (.20 + .56 * t) + dx, z + hh, z - hh)

    def cheek(v, sd, s):
        c = .35 + .65 * np.clip(v["mouthSmile" + s] * .6 + v["cheekSquint" + s] * .6, 0, 1); q = .11 * (.75 + .35 * c) * oval(2)
        return patch(sd * .86 + .17 * a, -.22 + .08 * c + q, -.22 + .08 * c - q)

    def lips(v):
        sn, c = np.sin(np.arccos(-a)), .42
        ux, uy = mouth_line(v, a, sn, 1.0); lx, ly = mouth_line(v, a, -sn, 1.0)
        th = (.048 * (1 - .45 * v["mouthPress_L"] - .4 * v["mouthRollLower"]) + .075 * v["mouthPucker"]) * np.maximum(1 - a ** 6, 0) ** .5 + .003
        return c * (a + (ux + lx) / 2), -.58 + c * uy + th, -.58 + c * ly - th

    def tongue(v):
        x, zt, zb = lips(v); op = float(np.clip((zt - zb - .2) / .35, 0, 1).max()); q = np.clip(a, -.8, .8)
        at = lambda A: np.interp(q, a, A); mid = zb + .02 + (zt - zb) * .34 * np.maximum(1 - (a / .8) ** 2, 0) ** .5 * op
        return patch(at(x), np.maximum(at(mid), at(zb) + .012) if op > .02 else at(zb) + .004, at(zb) + .004, .02 if op > .02 else -.05)
    for sd, s in ((1, "_L"), (-1, "_R")):
        h.add(lambda v, sd=sd, s=s: eye(v, sd, s), light, False); h.add(lambda v, sd=sd, s=s: brow(v, sd, s), amber, False); h.add(lambda v, sd=sd, s=s: cheek(v, sd, s), blush, False)
    h.add(lambda v: patch(*lips(v)), light, False); h.add(tongue, red, False)
    for y, k, r, m in ((-.60, 1.04, .30, white), (-.16, 1.10, .40, blue), (.36, 1.05, .44, blue), (.84, .80, .42, blue)):
        h.add(torus((0, y, .02), (0, 1, 0), 1.0, r, 1.12 * k, 1.04 * k, seg=140, k=20, puff=(10, .10)), m)
    h.add(blob((0, .75, .02), (1.0, .75, .95), 2.2), blue)
    for sd in (1, -1):
        h.add(torus((sd * 1.62, .12, 0), (1, 0, 0), .36, .20), white); h.add(lathe(disc(.34, .34, .14), (sd * 1.66, .12, 0), (1, 0, 0)), gold); h.add(lathe(disc(.10, .12, .04), (sd * 1.86, .12, 0), (1, 0, 0)), white)
    t = np.linspace(0, np.pi, 24)
    h.add(sweep(np.c_[0 * t, .05 - .42 * np.cos(t), 1.42 + .36 * np.sin(t)], np.full(24, .13), np.full(24, .13), np.c_[0 * t, -np.cos(t), np.sin(t)], 18, 2), white)
    h.add(torus((0, .20, -1.38), (0, 0, 1), .78, .26, puff=(10, .10), seg=100), blue); h.add(torus((0, .20, -1.70), (0, 0, 1), .80, .22, puff=(10, .10), seg=100), white)
    h.emit = lambda v: h.mats[blush].update(glow=.35 + .65 * min(1, .35 * (v["mouthSmile_L"] + v["mouthSmile_R"]) + .2 * (v["cheekSquint_L"] + v["cheekSquint_R"])))
    return h.finish()


BUILD = dict(goblin=goblin, raccoon=raccoon, machine=machine, glow=glow)

# ---------------------------------------------------------------- face values -> what the heads understand
GAIN = {"mouthPucker": .9, "mouthFunnel": 1.2, "browInnerUp": 1.4, "browOuterUp": 1.4, "browDown": 1.5, "mouthFrown": 1.6, "noseSneer": 1.6, "cheekPuff": 1.5,
        "mouthUpperUp": 1.1, "mouthLowerDown": 1.1, "mouthStretch": 1.2, "mouthShrugLower": 1.0, "mouthShrugUpper": .8, "eyeWide": 1.8, "eyeSquint": 1.0, "mouthPress": .8,
        "mouthLeft": 1.3, "mouthRight": 1.3, "jawLeft": 1.2, "jawRight": 1.2, "mouthClose": .4, "mouthDimple": .8}


def signals(bs, q, keys, face):
    """-> list of Values, one per frame, measured against the person's own resting face.
    Blinks, jaw and gaze come from pipeline.expression, so they behave the same as on the radio robot."""
    out = {}
    turn = 2 * (q[:, 1] * q[:, 3] + q[:, 0] * q[:, 2])
    far = np.clip((np.abs(turn) - .28) / .15, 0, 1)     # turned away: the far side of the face is guesswork
    for i, k in enumerate(keys):
        side = "_L" if k.endswith("Left") and k not in ("jawLeft", "mouthLeft") else "_R" if k.endswith("Right") and k not in ("jawRight", "mouthRight") else ""
        base = k[:-len("Left" if side == "_L" else "Right")] if side else k
        if base.startswith(("eyeBlink", "eyeLook")) or base == "jawOpen":
            continue
        v = bs[:, i]
        if base == "mouthSmile":
            v = np.clip((v - .6 * np.percentile(v, 20)) * 1.1, 0, 1)
        else:
            v = np.clip((v - np.percentile(v, 30) - .02) * GAIN.get(base, 1.0), 0, 1)
        out[base + side] = v
    for b in {k[:-2] for k in out if k.endswith("_L")}:
        l, r = out[b + "_L"], out[b + "_R"]; near = np.where(turn > 0, r, l)
        out[b + "_L"], out[b + "_R"] = l * (1 - far) + near * far, r * (1 - far) + near * far
    for s, i in (("_L", 0), ("_R", 1)):
        out["eyeBlink" + s] = face["blink"][:, i]
        smile = out["mouthSmile" + s]                   # MediaPipe hardly ever reports raised cheeks: a wide smile raises them
        out["cheekSquint" + s] = np.maximum(out.get("cheekSquint" + s, 0), .85 * np.clip((smile - .35) / .5, 0, 1))
        out["eyeWide" + s] = np.maximum(out.get("eyeWide" + s, 0), .8 * np.clip(face["brow"] * 1.6 - .5, 0, 1) * np.clip(face["jaw"] * 2, 0, 1))
        out["browDown" + s] = out["browDown" + s] * (1 - .7 * np.clip((smile - .4) / .4, 0, 1))   # a laugh is not anger
    out["jawOpen"] = face["jaw"]
    gx, gy = face["gaze"].T
    for s, d in (("_L", 1), ("_R", -1)):
        out["eyeLookOut" + s], out["eyeLookIn" + s] = np.maximum(gx * d, 0), np.maximum(-gx * d, 0)
        out["eyeLookUp" + s], out["eyeLookDown" + s] = np.maximum(gy, 0), np.maximum(-gy, 0)
    names = list(out); A = np.stack([out[k] for k in names], 1)
    return [Values(zip(names, row)) for row in A.tolist()]


SAMPLE = Values(mouthSmile_L=.75, mouthSmile_R=.75, cheekSquint_L=.35, cheekSquint_R=.35, browOuterUp_L=.25, browOuterUp_R=.25, browInnerUp=.2, jawOpen=.12)
