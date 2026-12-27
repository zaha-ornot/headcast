"""Draws the heads of heads.py into the frame buffer that render.py has already set up."""
import moderngl
import numpy as np

from . import heads

# dm -> cm, and cm up from mid-face. About twice as wide as a real head, so hair and headsets fit inside.
SIZE = {"goblin": (11.5, .6), "raccoon": (13.2, 1.8), "machine": (12.3, 1.2), "glow": (12.0, 1.0)}
BACK = -2.0                          # cm the middle of the head sits behind mid-face

SPACE = """
uniform vec4 uRect; uniform float uDist; uniform mat3 uR; uniform vec3 uPlace; uniform float uScale;
vec3 turn(vec3 p) { return vec3(p.x, p.z, -p.y); }
vec3 world(vec3 p) { return uR * (turn(p) * uScale + uPlace); }
vec4 screen(vec3 P) {                                // same picture as render.py's MESH_V
    float w = uDist - P.z; vec2 s = P.xy * uDist / w;
    vec2 n = vec2((s.x - uRect.x) / uRect.z, (-s.y - uRect.y) / uRect.w) * 2. - 1.;
    return vec4(n * w, (w - uDist) / 60. * w, w);
}
"""

LIGHT = """
uniform vec3 uKey, uKeyCol, uAmb; uniform float uDist;
vec3 studio(vec3 d, float r) {
    float s = mix(.05, .5, r);
    vec3 e = mix(vec3(.16, .13, .11), vec3(.62, .66, .74), smoothstep(-.35 - s, .55 + s, d.y)) * mix(1., .55, smoothstep(.2, -.9, d.z));
    float box = smoothstep(.80 - s, .90 + s * .4, dot(d, uKey));
    return e * uAmb * 1.5 + box * 2.4 * uKeyCol * mix(1., .4, r);
}
vec3 tone(vec3 o) { return pow(clamp(o * (1. + o * .12) / (1. + o * .42), 0., 1.), vec3(1. / 2.2)); }
"""

SKIN_V = "#version 330\nin vec3 pos, nor, col; in float ao; out vec3 P, N, C; out float A;" + SPACE + """
void main() { P = world(pos); N = uR * turn(nor); C = col; A = ao; gl_Position = screen(P); }"""

SKIN_F = "#version 330\nin vec3 P, N, C; in float A; out vec4 col; uniform vec3 uCol; uniform vec4 uMat; uniform float uGlow;" + LIGHT + """
void main() {                                        // uMat: roughness, metal, coat, soft
    vec3 v = normalize(vec3(0, 0, uDist) - P), n = normalize(N);
    if (dot(n, v) < 0.) n = -n;
    vec3 base = C.r < 0. ? uCol : C;
    float r = uMat.x, metal = uMat.y, soft = uMat.w;
    float nl = dot(n, uKey), nv = max(dot(n, v), .02), ao = A * mix(.62, 1., smoothstep(-.9, .35, n.y));
    // skin: light creeps round the edge and turns warm there
    vec3 key = mix(vec3(smoothstep(-.12, 1., nl)), smoothstep(vec3(-.45, -.28, -.22), vec3(1.), vec3(nl)), soft);
    vec3 o = base * (1. - metal) * (uAmb * (.62 + .38 * n.y) * ao + uKeyCol * key * mix(1., ao, .6));
    vec3 h = normalize(uKey + v); float a2 = max(r * r, .02); a2 *= a2;
    float nh = max(dot(n, h), 0.), q = nh * nh * (a2 - 1.) + 1., spec = min(a2 / (3.1416 * q * q), 12.) * .25 / mix(1., .3 + .7 * nv, .5);
    vec3 F0 = mix(vec3(.04), base, metal), F = F0 + (max(vec3(1. - r), F0) - F0) * pow(1. - nv, 5.);
    o += studio(reflect(-v, n), r) * F * ao + uKeyCol * spec * F * max(nl, 0.) * 2. * ao;
    float fc = (.04 + .96 * pow(1. - nv, 5.)) * uMat.z;
    o += studio(reflect(-v, n), .06) * fc * ao;
    o = tone(o);
    col = vec4(mix(o, pow(uCol, vec3(1. / 2.2)), clamp(uGlow, 0., 1.)), 1);
}"""

HAIR = """
uniform float uPx, uRad, uGrow; out vec3 P, N, C, T; out float K;
void hair(vec3 p, vec3 n, vec3 d0, vec3 d1, float len, float rad, vec3 c) {
    int i = gl_VertexID / 2; float t = float(i) / 3., s = float(gl_VertexID % 2) * 2. - 1.;
    vec3 q = p + len * (t * d0 * (1. - .5 * t) + .5 * t * t * d1);
    vec3 e = len * (d0 * (1. - t) + t * d1);
    P = world(q); T = normalize(uR * turn(e) + 1e-5); N = uR * turn(n);
    float w = max(uRad * rad * uScale * mix(1., .15, t), uPx * mix(.55, .25, t));      // never thinner than half a pixel
    P += normalize(cross(T, vec3(0, 0, uDist) - P)) * s * w;
    C = c; K = t; gl_Position = screen(P);
}"""

FUR_V = "#version 330\nin vec4 root; in vec3 jit, col; uniform sampler2D uPos, uNor; uniform float uLay;" + SPACE + HAIR + """
vec3 at(sampler2D s, vec2 c) {
    ivec2 z = textureSize(s, 0); ivec2 i = ivec2(floor(c)); vec2 f = c - vec2(i);
    int x1 = (i.y + 1) % z.x, y1 = min(i.x + 1, z.y - 1); i.y = i.y % z.x;
    return mix(mix(texelFetch(s, ivec2(i.y, i.x), 0).rgb, texelFetch(s, ivec2(x1, i.x), 0).rgb, f.y),
               mix(texelFetch(s, ivec2(i.y, y1), 0).rgb, texelFetch(s, ivec2(x1, y1), 0).rgb, f.y), f.x);
}
void main() {                                        // rides on the face as it is in this frame, combed away from the mouth
    vec3 p = at(uPos, root.xy), n = normalize(at(uNor, root.xy)), f = at(uPos, root.xy + vec2(1, 0)) - at(uPos, root.xy - vec2(1, 0));
    f = normalize(f - dot(f, n) * n + 1e-6) + vec3(0, .25, -.30);
    vec3 d0 = normalize(n * (1. - uLay) + f * uLay + jit);
    hair(p - n * .01, n, d0, normalize(d0 + f * .5 + vec3(0, 0, -.12)), root.z, root.w, col);
}"""

FREE_V = "#version 330\nin vec3 p, d0, d1, col; in float len;" + SPACE + HAIR + """
void main() { hair(p, normalize(d0), d0, d1, len, 1., col); }"""

HAIR_F = "#version 330\nin vec3 P, N, C, T; in float K; out vec4 col;" + LIGHT + """
void main() {
    vec3 v = normalize(vec3(0, 0, uDist) - P), n = normalize(N), t = normalize(T);
    float nl = smoothstep(-.35, 1., dot(n, uKey)), th = dot(t, normalize(uKey + v));
    float root = mix(.45, 1.08, smoothstep(0., .8, K));                      // darker where hairs crowd together
    vec3 o = C * root * (uAmb * (.66 + .34 * n.y) + uKeyCol * nl * mix(.75, 1., sqrt(max(0., 1. - pow(dot(t, uKey), 2.)))));
    o += uKeyCol * pow(sqrt(max(0., 1. - th * th)), 40.) * .10 * nl;
    col = vec4(tone(o), 1);
}"""


class HeadPainter:
    def __init__(self, gl):
        self.gl, self.ready = gl, {}
        self.skin = gl.program(vertex_shader=SKIN_V, fragment_shader=SKIN_F)
        self.fur = gl.program(vertex_shader=FUR_V, fragment_shader=HAIR_F)
        self.free = gl.program(vertex_shader=FREE_V, fragment_shader=HAIR_F)

    def _load(self, name):
        g, h = self.gl, heads.BUILD[name]()
        d = dict(h=h, moving=g.buffer(reserve=h.count * 24, dynamic=True))
        d["vao"] = g.vertex_array(self.skin, [(d["moving"], "3f 3f", "pos", "nor"), (g.buffer(np.c_[h.col, h.ao].astype("f4").tobytes()), "3f 1f", "col", "ao")], g.buffer(h.index.tobytes()))
        if h.fur:
            p = h.parts[0]; d["rows"] = slice(p["at"] + h.F.nin * h.F.seg, p["at"] + p["shape"][0] * h.F.seg)
            size = (h.F.seg, len(h.F.rho))
            d["pos"], d["nor"] = [g.texture(size, 3, dtype="f4", alignment=1) for _ in range(2)]
            d["fur"] = [(f, g.vertex_array(self.fur, [(g.buffer(f["data"].tobytes()), "4f 3f 3f/i", "root", "jit", "col")])) for f in h.fur]
        free = lambda p, d0, d1, ln: np.c_[p, d0, d1, ln].astype("f4").tobytes()
        col = lambda c: g.buffer(c.astype("f4").tobytes())
        lay = "3f 3f 3f 1f/i", "p", "d0", "d1", "len"
        d["still"] = [(s["rad"], len(s["len"]), g.vertex_array(self.free, [(g.buffer(free(s["p"], s["d0"], s["d1"], s["len"])), *lay), (col(s["col"]), "3f/i", "col")])) for s in h.still_hair]
        d["brow"] = []
        for b in h.brow_hair:
            buf = g.buffer(reserve=len(b.len) * 40, dynamic=True)
            d["brow"].append((b, buf, g.vertex_array(self.free, [(buf, *lay), (col(b.col), "3f/i", "col")])))
        d["free"] = free
        self.ready[name] = d
        return d

    def draw(self, name, rect, dist, R, light, values, px):
        """px: size of one drawn pixel in cm."""
        d = self.ready.get(name) or self._load(name)
        h = d["h"]
        scale, up = SIZE[name]
        h.update(values)
        d["moving"].write(np.hstack([h.pos, h.nor]).tobytes())
        same = {"uRect": rect, "uDist": dist, "uR": tuple(R.T.ravel()), "uPlace": (0.0, up, BACK), "uScale": scale, "uKey": tuple(light["dir"]), "uKeyCol": tuple(light["key"]), "uAmb": tuple(light["amb"])}
        for p in (self.skin, self.fur, self.free):
            for n, v in same.items():
                p[n].value = v
        p = self.skin
        for i, first, count in h.runs:
            m = h.mats[i]
            p["uCol"].value, p["uMat"].value, p["uGlow"].value = tuple(m["color"]), (m["rough"], m["metal"], m["coat"], m["soft"]), m["glow"]
            d["vao"].render(moderngl.TRIANGLES, count, first)
        if h.fur:
            d["pos"].write(np.ascontiguousarray(h.pos[d["rows"]]).tobytes()); d["nor"].write(np.ascontiguousarray(h.face_out(d["rows"])).tobytes())
            d["pos"].use(3); d["nor"].use(4); p = self.fur
            p["uPos"].value, p["uNor"].value, p["uPx"].value = 3, 4, px
            for f, vao in d["fur"]:
                p["uRad"].value, p["uLay"].value = f["rad"], f["lay"]
                vao.render(moderngl.TRIANGLE_STRIP, 8, instances=f["n"])
        p = self.free
        p["uPx"].value = px
        for rad, n, vao in d["still"]:
            p["uRad"].value = rad; vao.render(moderngl.TRIANGLE_STRIP, 8, instances=n)
        for b, buf, vao in d["brow"]:
            buf.write(d["free"](*b())); p["uRad"].value = .009 if name == "goblin" else .008
            vao.render(moderngl.TRIANGLE_STRIP, 8, instances=len(b.len))
