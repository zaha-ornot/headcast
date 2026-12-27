"""Video in/out. Frames stay in their original YUV planes from decoder to encoder, so every pixel
that a character does not cover is passed on untouched and no colour conversion is paid for."""
from fractions import Fraction
from queue import Queue
from threading import Thread, Event

import av
import cv2
import numpy as np

# x264 is GPL, so it is never picked on its own: GPU encoders first, then Windows' built-in one.
ENCODERS = [
    ("h264_nvenc", {"preset": "p4", "rc": "vbr", "cq": "24", "b": "0"}),
    ("h264_qsv", {"global_quality": "23"}),
    ("h264_amf", {"quality": "balanced", "rc": "cqp", "qp_i": "22", "qp_p": "24"}),
    ("h264_mf", {"rate_control": "quality", "quality": "80"}),
]


class Frame:
    __slots__ = ("y", "u", "v", "t", "bt709", "full")

    def __init__(self, y, u, v, t, bt709, full):
        self.y, self.u, self.v, self.t, self.bt709, self.full = y, u, v, t, bt709, full

    @property
    def size(self):
        return self.y.shape[1], self.y.shape[0]


def _plane(p, w, h):
    return np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:h, :w]


def to_frame(f, t):
    """PyAV frame -> upright, even-sized YUV420 planes (writable copies)."""
    if f.format.name not in ("yuv420p", "yuvj420p"):
        f = f.reformat(format="yuv420p")
    w, h = f.width & ~1, f.height & ~1
    planes = [_plane(f.planes[0], w, h), _plane(f.planes[1], w // 2, h // 2), _plane(f.planes[2], w // 2, h // 2)]
    k = int(round((getattr(f, "rotation", 0) or 0) / 90)) % 4
    planes = [np.ascontiguousarray(np.rot90(p, k)) if k else p.copy() for p in planes]
    cs = int(f.colorspace)
    return Frame(*planes, t, cs == 1 or (cs not in (5, 6) and max(w, h) >= 1280), int(f.color_range) == 2)


def small_yuv(fr, long_side=None):
    """I420 copy for analysis, optionally shrunk (half the memory of RGB)."""
    w, h = fr.size
    y, u, v = fr.y, fr.u, fr.v
    if long_side and max(w, h) > long_side:
        k = long_side / max(w, h)
        w, h = int(w * k) & ~1, int(h * k) & ~1
        y = cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA)
        u = cv2.resize(u, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        v = cv2.resize(v, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return np.concatenate([y.ravel(), u.ravel(), v.ravel()]).reshape(h * 3 // 2, w)


def to_rgb(buf):
    return cv2.cvtColor(buf, cv2.COLOR_YUV2RGB_I420)


class BadVideo(Exception):
    """Something the user can act on; the message is shown as is."""


def probe(path):
    try:
        with av.open(path) as c:
            if not c.streams.video:
                raise BadVideo("영상이 들어 있지 않은 파일입니다.")
            s = c.streams.video[0]
            fps = float(s.average_rate or s.guessed_rate or 30)
            dur = float(s.duration * s.time_base) if s.duration else float(c.duration or 0) / av.time_base
            f = next(c.decode(s), None)
            if f is None:
                raise BadVideo("영상을 읽을 수 없습니다.")
            w, h = to_frame(f, 0).size
            return {"width": w, "height": h, "fps": fps, "duration": dur, "audio": bool(c.streams.audio)}
    except av.error.FFmpegError:
        raise BadVideo("이 파일은 영상으로 열 수 없습니다.") from None


def frames(path, start=0.0, dur=0.0, ahead=8):
    """Decode on a separate thread, a few frames ahead of the consumer."""
    q, stop = Queue(ahead), Event()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return
            except Exception:
                pass

    def work():
        try:
            with av.open(path) as c:
                s = c.streams.video[0]
                s.thread_type = "AUTO"
                base = float((s.start_time or 0) * s.time_base)
                if start > 0:
                    c.seek(int((start + base) / s.time_base), stream=s)
                last = -1e9
                for f in c.decode(s):
                    if stop.is_set():
                        return
                    if f.pts is None:
                        continue
                    at = float(f.pts * s.time_base) - base          # compared unshifted, so neighbouring
                    if (start > 0 and at < start) or at <= last:    # pieces never share or lose a frame
                        continue
                    if dur and at >= start + dur:
                        break
                    last = at
                    put(to_frame(f, at - start))
            put(None)
        except Exception as e:
            put(e)

    th = Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            x = q.get()
            if x is None:
                return
            if isinstance(x, Exception):
                raise x
            yield x
    finally:
        stop.set()
        th.join(5)


class Writer:
    TB = Fraction(1, 90000)

    def __init__(self, path, w, h, fps, like, src=None, start=0.0, dur=0.0):
        self.src, self.start, self.dur = src, start, dur
        self.encoder, self.gain = None, 1.0
        for name, opts in ENCODERS:
            if name in av.codecs_available and self._works(name, opts, w, h):
                self.encoder = name
                break
        if not self.encoder:
            raise BadVideo("이 컴퓨터에서 쓸 수 있는 H.264 인코더를 찾지 못했습니다.")
        self.c = av.open(path, "w", options={"movflags": "+faststart"})
        self.v = self.c.add_stream(self.encoder, rate=Fraction(fps).limit_denominator(1001), options=opts)
        self._setup(self.v.codec_context, w, h)
        self.cs = 1 if like.bt709 else 5
        cc = self.v.codec_context
        cc.colorspace, cc.color_range = self.cs, 2 if like.full else 1
        self.a = None
        self.ain = None
        if src:
            self.ain = av.open(src)
            if self.ain.streams.audio:
                self.a = self.c.add_stream("aac", rate=48000, layout="stereo")
                self.a.bit_rate = 192000

    def _setup(self, cc, w, h):
        cc.width, cc.height, cc.pix_fmt = w, h, "nv12" if self.encoder == "h264_mf" else "yuv420p"
        cc.time_base = self.TB
        cc.bit_rate = int(w * h * 30 * 0.12) if self.encoder == "h264_mf" else 0

    @staticmethod
    def _works(name, opts, w, h):
        """An encoder can be compiled in without matching hardware: try one real frame."""
        try:
            cc = av.CodecContext.create(name, "w")
            cc.width, cc.height, cc.time_base = w, h, Fraction(1, 30)
            cc.framerate = Fraction(30)
            cc.pix_fmt = "nv12" if name == "h264_mf" else "yuv420p"
            cc.options = opts
            f = av.VideoFrame(w, h, cc.pix_fmt)
            f.pts = 0
            cc.encode(f)
            cc.encode(None)
            return True
        except Exception:
            return False

    def write(self, fr):
        w, h = fr.size
        buf = np.concatenate([fr.y.ravel(), fr.u.ravel(), fr.v.ravel()]).reshape(h * 3 // 2, w)
        f = av.VideoFrame.from_ndarray(buf, format="yuv420p")
        f.colorspace, f.color_range = self.cs, 2 if fr.full else 1
        if self.v.codec_context.pix_fmt != "yuv420p":
            f = f.reformat(format=self.v.codec_context.pix_fmt)
        f.pts, f.time_base = int(round(fr.t * 90000)), self.TB
        self.c.mux(self.v.encode(f))

    def _audio(self):
        s = self.ain.streams.audio[0]
        vs = self.ain.streams.video[0]
        base = float((vs.start_time or 0) * vs.time_base) + self.start      # audio is timed against the picture
        if self.start > 0:
            self.ain.seek(int(max(0, base - 0.1) * av.time_base))
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=48000)
        limit = int(self.dur * 48000) if self.dur else None
        fifo, pos, size = av.AudioFifo(), None, self.a.codec_context.frame_size or 1024

        def push(arr):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(arr), format="fltp", layout="stereo")
            f.sample_rate, f.pts = 48000, None
            fifo.write(f)

        def drain(partial=False):
            while True:
                f = fifo.read(size, partial)
                if f is None:
                    return
                f.pts, f.time_base = drain.n, Fraction(1, 48000)
                drain.n += f.samples
                self.c.mux(self.a.encode(f))
        drain.n = 0
        for frame in self.ain.decode(s):
            if frame.pts is None:
                continue
            at = int(round((float(frame.pts * frame.time_base) - base) * 48000))
            for r in rs.resample(frame):
                arr = r.to_ndarray()
                if self.gain != 1:
                    arr = np.clip(arr * self.gain, -.98, .98)
                if pos is None:
                    pos = 0
                    if at > 0:
                        push(np.zeros((2, at), np.float32)); pos = at
                if at < 0:                                  # starts before the cut
                    cut = min(-at, arr.shape[1])
                    arr, at = arr[:, cut:], at + cut
                elif at - pos > 2400:                       # real gap in the recording
                    push(np.zeros((2, at - pos), np.float32)); pos = at
                if limit is not None:
                    arr = arr[:, :max(0, limit - pos)]
                if arr.shape[1]:
                    push(arr); pos += arr.shape[1]
            drain()
            if limit is not None and pos is not None and pos >= limit:
                break
        drain(True)
        self.c.mux(self.a.encode(None))

    def close(self):
        self.c.mux(self.v.encode(None))
        if self.a is not None:
            self._audio()
        if self.ain:
            self.ain.close()
        self.c.close()

    def abort(self):
        for c in (self.ain, self.c):
            try:
                c and c.close()
            except Exception:
                pass
