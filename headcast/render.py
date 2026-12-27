"""Draw the radio robot's head on the GPU and lay it over the original planes.

Only the box around each head is drawn. The last shader outputs premultiplied YUV + alpha, so the
CPU has a single cheap blend per plane left to do.
"""
import os

import cv2
import moderngl
import numpy as np

from . import heads
from .heads_gl import HeadPainter
from .pixel import grid

# id, name, body tint (None = the original wood), side dials
CHARACTERS = [("radio", "우드", None, None), ("mint", "민트", (.30, .62, .52), (.75, .33, .10)),
              ("coral", "코랄", (.86, .27, .20), (.10, .14, .22)), ("white", "화이트", (.78, .78, .76), (.42, .12, .07)),
              ("navy", "네이비", (.07, .14, .32), (.62, .45, .16)), ("violet", "바이올렛", (.36, .24, .66), (.10, .30, .34))]
CHARACTERS += [(i, n, None, None) for i, n in heads.HEADS]       # heads that change shape, see heads.py
IDS = [c[0] for c in CHARACTERS]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALE = 161.0                        # model metres -> cm on a real head; hides hair and a dropped jaw
CENTRE = (0.0, 1.8605, 0.0)          # middle of the radio's body in the model file
PLACE = (0.0, 4.3, -3.5)             # where that point sits, cm from mid-face
SIDE, UP, DOWN = 37.0, 42.0, 27.0    # cm drawn around the anchor

VERT = "#version 330\nin vec2 p; out vec2 uv; void main(){ uv = p * .5 + .5; gl_Position = vec4(p, 0, 1); }"

SHADOW = """#version 330
in vec2 uv; out vec4 col; uniform vec4 uRect; uniform float uLean, uSink;
void main() {                                        // what the big head shades: neck and chest
    vec2 c = vec2(uRect.x + uv.x * uRect.z, -(uRect.y + uv.y * uRect.w));
    vec2 s = (c - vec2(-uLean * 3., uSink)) / vec2(12., 5.5);
    col = vec4(0, 0, 0, .40 * exp(-dot(s, s) * 1.3) * smoothstep(-26., -20., c.y));
}"""

MESH_V = """#version 330
in vec3 pos, nor; in vec2 tc; in float mat;
uniform vec4 uRect; uniform float uDist; uniform mat3 uR; uniform vec3 uCentre, uPlace; uniform float uScale;
out vec3 P, N, O; out vec2 T; flat out int M;
void main() {
    O = pos - uCentre;
    P = uR * (O * uScale + uPlace); N = uR * nor; T = tc; M = int(mat + .5);
    float w = uDist - P.z;                           // the camera looks down -z from uDist away
    vec2 s = P.xy * uDist / w;                       // cm at the anchor's depth
    vec2 n = vec2((s.x - uRect.x) / uRect.z, (-s.y - uRect.y) / uRect.w) * 2. - 1.;
    gl_Position = vec4(n * w, (w - uDist) / 60. * w, w);
}"""

MESH_F = """#version 330
in vec3 P, N, O; in vec2 T; flat in int M; out vec4 col;
uniform vec3 uCol[16]; uniform vec3 uMRK[16]; uniform sampler2D uWood, uFace;
uniform vec3 uKey, uKeyCol, uAmb, uTint, uDial; uniform float uDist, uPaint;

// a small photo studio, so copper has something to reflect: bright sky, darker floor, two soft boxes
vec3 studio(vec3 d, float r) {
    float s = mix(.05, .5, r);
    vec3 e = mix(vec3(.16, .13, .11), vec3(.62, .66, .74), smoothstep(-.35 - s, .55 + s, d.y));
    e *= mix(1., .55, smoothstep(.2, -.9, d.z));
    float box = smoothstep(.80 - s, .90 + s * .4, dot(d, uKey));
    float strip = smoothstep(.10 + s, .02, abs(d.x + sign(uKey.x + .001) * .80)) * smoothstep(-.5, .1, d.y) * .8;
    return e * uAmb * 1.5 + (box * 2.4 + strip) * uKeyCol * mix(1., .4, r);
}
void main() {
    vec3 v = normalize(vec3(0, 0, uDist) - P), n = normalize(N);
    if (dot(n, v) < 0.) n = -n;                      // some parts are modelled inside out
    int kind = int(uMRK[M].z + .5);
    float metal = uMRK[M].x, rough = uMRK[M].y;
    vec3 base = uCol[M];
    if (kind == 3) {
        vec3 w = texture(uWood, T).rgb; w = pow(w, vec3(2.2));
        base = mix(w, uTint * (.82 + .8 * dot(w, vec3(.33))), uPaint);
        rough = mix(rough, .34, uPaint);
    }
    if (uPaint > .5 && M == DIAL) base = uDial;
    if (uPaint > .5 && M == PLATE) base = uTint;             // front plate: what tells two robots apart head-on
    float nl = dot(n, uKey), nv = max(dot(n, v), .02);
    // cheap occlusion: recesses of the front, and the underside
    float ao = mix(.62, 1., smoothstep(-.9, .35, n.y)) ;
    vec3 h = normalize(uKey + v); float a2 = max(rough * rough, .02); a2 *= a2;
    float nh = max(dot(n, h), 0.), q = nh * nh * (a2 - 1.) + 1.;
    float spec = min(a2 / (3.1416 * q * q), 12.) * .25 / mix(1., .3 + .7 * nv, .5);
    vec3 F0 = mix(vec3(.04), base, metal), F = F0 + (max(vec3(1. - rough), F0) - F0) * pow(1. - nv, 5.);
    vec3 o = base * (1. - metal) * (uAmb * (.62 + .38 * n.y) * ao + uKeyCol * smoothstep(-.15, 1., nl));
    o += studio(reflect(-v, n), rough) * F * ao;
    o += uKeyCol * spec * F * max(nl, 0.) * 2.;
    vec3 led = vec3(0);
    if (kind == 1 || kind == 2) {
        o *= .16;
        vec2 g = kind == 1 ? vec2(T.x * 36., (T.y * 418. - 9.) / 25.) : vec2(T.x * 36., T.y * 12.);
        float top = kind == 1 ? 0. : 16., rows = kind == 1 ? 16. : 12.;
        vec2 fw2 = fwidth(g); float fw = max(fw2.x, fw2.y);
        vec2 c = floor(g), f = abs(g - c - .5) - .24;
        if (c.x >= 0. && c.x < 36. && c.y >= 0. && c.y < rows) {
            vec3 on = texelFetch(uFace, ivec2(c.x, c.y + top), 0).rgb;
            float dot_ = 1. - smoothstep(.16 - fw * .5, .16 + fw * .5, length(max(f, 0.)));
            dot_ = mix(dot_, .74, smoothstep(.35, .8, fw));             // far away the dots melt together
            led = pow(max(on, vec3(.037)), vec3(2.2)) * dot_ * 1.15;
        }
        // light spilling over the glass around lit dots
        vec3 b = vec3(0);
        for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
            ivec2 k = ivec2(c) + ivec2(x, y);
            if (k.x >= 0 && k.x < 36 && k.y >= 0 && k.y < int(rows)) b += pow(texelFetch(uFace, k + ivec2(0, top), 0).rgb, vec3(2.2)) * exp(-dot(g - vec2(k) - .5, g - vec2(k) - .5) * .45);
        }
        led += b * .035;
    }
    o = o * (1. + o * .12) / (1. + o * .42) + led;
    col = vec4(pow(clamp(o, 0., 1.), vec3(1. / 2.2)), 1);
}"""

RESOLVE = """#version 330
in vec2 uv; out vec4 col; uniform sampler2D tex; uniform int uSS; uniform vec3 uK; uniform vec4 uRange;
void main() {
    vec4 s = vec4(0); ivec2 b = ivec2(gl_FragCoord.xy) * uSS;
    for (int y = 0; y < uSS; y++) for (int x = 0; x < uSS; x++) s += texelFetch(tex, b + ivec2(x, y), 0);
    s /= float(uSS * uSS);
    float Y = dot(s.rgb, uK);                                   // premultiplied all the way
    vec2 C = vec2((s.b - Y) / (2. * (1. - uK.b)), (s.r - Y) / (2. * (1. - uK.r)));
    col = vec4(Y * uRange.y + uRange.x * s.a, C * uRange.z + uRange.w * s.a, s.a);
}"""


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Renderer:
    def __init__(self):
        g = self.gl = moderngl.create_standalone_context()
        self.quad = g.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4"))
        self.fbos = {}
        self.res = g.program(vertex_shader=VERT, fragment_shader=RESOLVE)
        self.res_vao = g.vertex_array(self.res, [(self.quad, "2f", "p")])
        self.shadow = g.program(vertex_shader=VERT, fragment_shader=SHADOW)
        self.shadow_vao = g.vertex_array(self.shadow, [(self.quad, "2f", "p")])
        d = np.load(os.path.join(ROOT, "assets", "radio.npz"))
        dial, plate = [list(d["names"]).index(n) for n in ("radio_nd", "radio_cream")]
        p = self.mesh = g.program(vertex_shader=MESH_V, fragment_shader=MESH_F.replace("DIAL", str(dial)).replace("PLATE", str(plate)))
        self.vao = g.vertex_array(p, [(g.buffer(d["v"].tobytes()), "3f 3f 2f 1f", "pos", "nor", "tc", "mat")], g.buffer(d["i"].tobytes()))
        col, mrk = np.zeros((16, 3), "f4"), np.zeros((16, 3), "f4")
        n = len(d["color"])
        col[:n], mrk[:n] = d["color"], np.stack([d["metal"], d["rough"], d["kind"]], 1)
        p["uCol"].write(col.tobytes()); p["uMRK"].write(mrk.tobytes())
        w = d["wood"]
        self.wood = g.texture(w.shape[1::-1], 3, np.ascontiguousarray(w).tobytes(), alignment=1)
        self.wood.build_mipmaps(); self.wood.anisotropy = 8
        self.face = g.texture((36, 28), 3, alignment=1)
        self.face.filter = (moderngl.NEAREST, moderngl.NEAREST)
        p["uWood"].value, p["uFace"].value = 1, 2
        p["uScale"].value, p["uCentre"].value, p["uPlace"].value = SCALE, CENTRE, PLACE
        self.samples = min(8, g.max_samples)
        self.painter = None

    def fbo(self, w, h):
        """Buffers grow in steps of 64 and are reused, so a moving head does not reallocate each frame."""
        w, h = (w + 63) // 64 * 64, (h + 63) // 64 * 64
        cur = self.fbos.get("b")
        if cur is None or cur[0].width < w or cur[0].height < h:
            if cur:
                w, h = max(w, cur[0].width), max(h, cur[0].height)
                for x in cur:
                    x.release()
            g = self.gl
            c, z, t, o = g.renderbuffer((w, h), 4, samples=self.samples), g.depth_renderbuffer((w, h), samples=self.samples), g.texture((w, h), 4), g.texture((w, h), 4)
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            cur = self.fbos["b"] = (g.framebuffer([c], z), g.framebuffer([t]), g.framebuffer([o]), t, c, z, o)
        return cur

    def head(self, W, H, name, pose, light, bt709=True, full=False):
        """-> (x0, y0, yuva premultiplied uint8) for the part of the box inside the picture, or None."""
        g = self.gl
        k = pose["k"] * H                                 # px per cm
        cx, cy = pose["x"] * H, pose["y"] * H
        ev = lambda v, f: int(f(v / 2)) * 2
        x0, y0 = max(0, ev(cx - SIDE * k, np.floor)), max(0, ev(cy - UP * k, np.floor))
        x1, y1 = min(W, ev(cx + SIDE * k, np.ceil)), min(H, ev(cy + DOWN * k, np.ceil))
        w, h = x1 - x0, y1 - y0
        if w < 4 or h < 4 or k < 0.3:
            return None
        ss = 2 if k < 12 and max(w, h) < 1000 else 1      # small heads: extra samples for the LED dots
        rect = ((x0 - cx) / k, (y0 - cy) / k, w / k, h / k)
        big, flat, out, tex = self.fbo(w * ss, h * ss)[:4]
        R = rot(pose["q"])
        big.use(); g.viewport = (0, 0, w * ss, h * ss)
        g.clear(0, 0, 0, 0, 1.0)
        g.disable(moderngl.DEPTH_TEST)
        s = self.shadow
        s["uRect"].value, s["uLean"].value, s["uSink"].value = rect, float(light["dir"][0]), -15.0
        self.shadow_vao.render(moderngl.TRIANGLE_STRIP)
        g.enable(moderngl.DEPTH_TEST)
        dist = float(np.clip(0.5 / np.tan(np.radians(25)) / pose["k"], 70, 400))
        if name in heads.NAMES:
            self.painter = self.painter or HeadPainter(g)
            self.painter.draw(name, rect, dist, R, light, pose["values"], 1 / (k * ss))
        else:
            self._radio(name, rect, dist, R, light, pose["face"])
        g.disable(moderngl.DEPTH_TEST)
        g.copy_framebuffer(flat, big)
        out.use(); g.viewport = (0, 0, w, h)
        tex.use(0)
        self.res["uSS"].value = ss
        self.res["uK"].value = (.2126, .7152, .0722) if bt709 else (.299, .587, .114)
        self.res["uRange"].value = (0, 1, 1, 128 / 255) if full else (16 / 255, 219 / 255, 224 / 255, 128 / 255)
        self.res_vao.render(moderngl.TRIANGLE_STRIP)
        data = np.frombuffer(out.read(viewport=(0, 0, w, h), components=4, alignment=1), np.uint8).reshape(h, w, 4)
        return x0, y0, data

    def _radio(self, name, rect, dist, R, light, face):
        _, _, tint, dial = CHARACTERS[IDS.index(name)]
        p = self.mesh
        for n, v in {"uRect": rect, "uDist": dist,
                     "uR": tuple(R.T.ravel()), "uKey": tuple(light["dir"]), "uKeyCol": tuple(light["key"]),
                     "uAmb": tuple(light["amb"]), "uPaint": float(tint is not None), "uTint": tint or (1, 1, 1),
                     "uDial": dial or (0, 0, 0)}.items():
            p[n].value = v
        self.wood.use(1)
        self.face.write(face.tobytes(), alignment=1); self.face.use(2)
        self.vao.render()

    def onto(self, fr, name, pose, light):
        W, H = fr.size
        r = self.head(W, H, name, pose, light, fr.bt709, fr.full)
        if r is None:
            return
        x0, y0, d = r
        h, w = d.shape[:2]
        y, u, v, a = cv2.split(d)
        half = lambda c: cv2.resize(c, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        for plane, src, al, X, Y, ww, hh in ((fr.y, y, a, x0, y0, w, h), (fr.u, half(u), half(a), x0 // 2, y0 // 2, w // 2, h // 2),
                                             (fr.v, half(v), half(a), x0 // 2, y0 // 2, w // 2, h // 2)):
            roi = plane[Y:Y + hh, X:X + ww]
            roi[:] = cv2.add(cv2.multiply(roi, cv2.bitwise_not(al), scale=1 / 255), src)

    def portrait(self, name, size=360):
        """Picture for the character picker, RGBA."""
        a, b = np.radians(-14) / 2, np.radians(4) / 2
        q = np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a) * np.cos(b), -np.sin(a) * np.sin(b)])
        d = np.array([-.45, .55, .70])
        light = dict(dir=d / np.linalg.norm(d), key=np.array([1.5] * 3), amb=np.array([.75, .78, .85]))
        x0, y0, d = self.head(size, size, name, dict(x=.47, y=.64, k=1 / 60, q=q, face=grid((0, 0), (0, 0), .5, .9, joy=True), values=heads.SAMPLE), light, True, True)
        im = np.zeros((size, size, 4), np.float32)
        im[y0:y0 + d.shape[0], x0:x0 + d.shape[1]] = d
        al = np.maximum(im[..., 3:], 1)
        Y, U, V = [im[..., i:i + 1] / al for i in range(3)]
        U, V = U - 128 / 255, V - 128 / 255
        rgb = np.concatenate([Y + 1.5748 * V, Y - .1873 * U - .4681 * V, Y + 1.8556 * U], 2)
        return np.concatenate([np.clip(rgb * 255, 0, 255), im[..., 3:]], 2).astype(np.uint8)

    def close(self):
        self.gl.release()
