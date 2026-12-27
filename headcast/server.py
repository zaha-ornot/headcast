"""이 컴퓨터에서만 열리는 화면. python -m headcast.server"""
import base64
import os
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import unquote

import cv2
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import pipeline
from .heads import NAMES
from .media import BadVideo, probe
from .render import CHARACTERS, IDS, ROOT, Renderer

PORT = int(os.environ.get("HEADCAST_PORT", 8795))
DATA = os.path.join(ROOT, "data")
UP, OUT, PIC = (os.path.join(DATA, d) for d in ("uploads", "results", "portraits"))
for d in (UP, OUT, PIC):
    os.makedirs(d, exist_ok=True)

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
uploads, jobs = {}, {}
worker = ThreadPoolExecutor(1)              # one video at a time: each one already uses the whole machine


@app.middleware("http")
async def same_site(req: Request, nxt):
    """Other websites open in the same browser must not be able to start work here."""
    o = req.headers.get("origin")
    if req.method != "GET" and o and o not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
        return JSONResponse({"detail": "허용되지 않은 요청입니다."}, 403)
    return await nxt(req)


def tidy():
    """Uploaded copies (never the user's own files) older than a day; results are kept."""
    for n in os.listdir(UP):
        p = os.path.join(UP, n)
        if time.time() - os.path.getmtime(p) > 86400:
            os.remove(p)
    for n in os.listdir(OUT):
        if n.endswith(".part.mp4"):
            os.remove(os.path.join(OUT, n))


def portraits():
    src = max(os.path.getmtime(os.path.join(ROOT, *p)) for p in (("headcast", "render.py"), ("headcast", "heads.py"), ("headcast", "heads_gl.py"), ("assets", "radio.npz")))
    todo = [i for i in IDS if not os.path.exists(os.path.join(PIC, i + ".png")) or os.path.getmtime(os.path.join(PIC, i + ".png")) < src]
    if todo:
        r = Renderer()
        for i in todo:
            im = r.portrait(i)
            cv2.imencode(".png", im[..., [2, 1, 0, 3]])[1].tofile(os.path.join(PIC, i + ".png"))
        r.close()


@app.get("/")
def home():
    return FileResponse(os.path.join(ROOT, "web", "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/api/characters")
def characters():
    return [{"id": c[0], "name": c[1]} for c in CHARACTERS]


@app.get("/api/characters/{cid}.png")
def portrait(cid: str):
    if cid not in IDS:
        raise HTTPException(404)
    return FileResponse(os.path.join(PIC, cid + ".png"), headers={"Cache-Control": "no-cache"})


@app.post("/api/videos")
async def upload(req: Request):
    name = os.path.basename(unquote(req.headers.get("x-name", "영상")).replace("\\", "/"))[:120]
    vid = uuid.uuid4().hex
    path = os.path.join(UP, vid + ".video")
    try:
        with open(path, "wb") as f:
            async for part in req.stream():
                await run_in_threadpool(f.write, part)
        info = await run_in_threadpool(probe, path)
    except BaseException as e:
        if os.path.exists(path):
            os.remove(path)
        if isinstance(e, Exception):
            raise HTTPException(400, str(e) if isinstance(e, BadVideo) else "이 파일은 영상으로 열 수 없습니다.")
        raise
    uploads[vid] = {"path": path, "name": name, "scan": None}
    return {"id": vid, "name": name, **info}


def work(job):
    u = uploads[job["video"]]
    stop = lambda: job["stop"]
    try:
        if stop():
            raise InterruptedError
        job["t0"] = time.time()
        if u["scan"] is None:
            job["step"] = "scan"
            u["scan"] = pipeline.scan(u["path"], progress=lambda v: job.update(p=v * .6), cancel=stop)
        res = u["scan"]
        if not res["people"]:
            raise BadVideo("영상에서 얼굴을 찾지 못했습니다. 얼굴이 더 크게 나오는 영상으로 해 보세요.")
        n, pick = len(res["people"]), job["pick"]
        cast = job["cast"] or [pick[i % len(pick)] for i in range(n)]
        job["cast"] = (cast + [None] * n)[:n]
        a = job["p"]
        job["step"] = "draw"
        stem = "".join(c for c in os.path.splitext(u["name"])[0] if c not in '<>:"/\\|?*' and ord(c) > 31).strip(" .") or "영상"
        kind = "캐릭터" if any(c in NAMES for c in job["cast"]) else "라디오"
        job["file"] = f"{stem}_{kind}_{job['id'][:6]}.mp4"
        pipeline.render(u["path"], res, job["cast"], os.path.join(OUT, job["file"]),
                        progress=lambda v: job.update(p=a + (1 - a) * v), cancel=stop)
        job.update(state="done", p=1.0, took=round(time.time() - job["t0"], 1), people=[
            {"thumb": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", p["thumb"][..., ::-1])[1]).decode(),
             "share": round(p["share"], 3), "character": c} for p, c in zip(res["people"], job["cast"])])
    except InterruptedError:
        job["state"] = "stopped"
    except Exception as e:
        import traceback
        traceback.print_exc()
        job.update(state="failed", error=str(e) if isinstance(e, BadVideo) else "만드는 중에 문제가 생겼습니다. 실행 창에 자세한 내용이 있습니다.")


@app.post("/api/jobs")
def start(video: str = Body(), pick: list[str] = Body(default=[]), cast: list[str | None] = Body(default=[])):
    if video not in uploads:
        raise HTTPException(404, "영상을 다시 넣어 주세요.")
    pick = [c for c in pick if c in IDS]
    if not pick and not cast:
        raise HTTPException(400, "캐릭터를 골라 주세요.")
    j = {"id": uuid.uuid4().hex, "video": video, "pick": pick, "cast": [c if c in IDS else None for c in cast],
         "state": "running", "step": "wait", "p": 0.0, "stop": False}
    jobs[j["id"]] = j
    worker.submit(work, j)
    return {"id": j["id"]}


def job_of(jid):
    if jid not in jobs:
        raise HTTPException(404)
    return jobs[jid]


@app.get("/api/jobs/{jid}")
def status(jid: str):
    j = job_of(jid)
    return {k: j.get(k) for k in ("id", "state", "step", "p", "error", "people", "file", "took")}


@app.post("/api/jobs/{jid}/stop")
def stop(jid: str):
    job_of(jid)["stop"] = True
    return {}


@app.get("/api/jobs/{jid}/video")
def result(jid: str, download: bool = False):
    j = job_of(jid)
    if j["state"] != "done":
        raise HTTPException(404)
    return FileResponse(os.path.join(OUT, j["file"]), media_type="video/mp4", filename=j["file"] if download else None)


def main():
    import uvicorn
    tidy()
    portraits()
    if not os.environ.get("HEADCAST_NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    print(f"\n  http://127.0.0.1:{PORT} 에서 열립니다. 이 창을 닫으면 꺼집니다.\n")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
