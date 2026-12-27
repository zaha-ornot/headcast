"""라디오 로봇 GLB에서 머리(본체, 눈 화면, 입 화면)만 떼어 assets/radio.npz로 저장한다.
python tools/extract_robot.py 로봇.glb   (로봇 모델이 바뀌면 다시 실행)"""
import json, struct, sys, os
import cv2
import numpy as np

b = open(sys.argv[1], "rb").read()
n = struct.unpack("<I", b[12:16])[0]
j, bin_ = json.loads(b[20:20 + n]), b[28 + n:]
T = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
C = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def acc(i):
    a = j["accessors"][i]; v = j["bufferViews"][a["bufferView"]]
    o = v.get("byteOffset", 0) + a.get("byteOffset", 0); c = C[a["type"]]; t = np.dtype(T[a["componentType"]])
    st = v.get("byteStride", t.itemsize * c)
    if st == t.itemsize * c:
        return np.frombuffer(bin_, t, a["count"] * c, o).reshape(-1, c)
    return np.stack([np.frombuffer(bin_, t, c, o + k * st) for k in range(a["count"])])


V, I, mats, off = [], [], [], 0
for m in j["meshes"]:
    kind = 1 if m["name"].startswith("radio_screen_eyes") else 2 if m["name"].startswith("radio_screen_mouth") else 0 if m["name"].startswith("radio_head") else None
    if kind is None:
        continue
    for p in m["primitives"]:
        a = p["attributes"]; mt = j["materials"][p["material"]]; pb = mt.get("pbrMetallicRoughness", {})
        pos, nor = acc(a["POSITION"]), acc(a["NORMAL"])
        uv = acc(a["TEXCOORD_0"]) if "TEXCOORD_0" in a else np.zeros((len(pos), 2), "f4")
        V.append(np.hstack([pos, nor, uv, np.full((len(pos), 1), len(mats), "f4")])); I.append(acc(p["indices"]).ravel().astype("u4") + off); off += len(pos)
        tex = "baseColorTexture" in pb
        mats.append((mt["name"], pb.get("baseColorFactor", [1, 1, 1, 1])[:3], pb.get("metallicFactor", 1), pb.get("roughnessFactor", 1), 3 if tex else kind))
        print(m["name"], mt["name"], len(pos), pos.min(0).round(3), pos.max(0).round(3), "uv", uv.min(0).round(2), uv.max(0).round(2), mats[-1][1:])
V, I = np.vstack(V).astype("f4"), np.concatenate(I)
im = j["images"][j["textures"][0]["source"]]; v = j["bufferViews"][im["bufferView"]]
wood = cv2.imdecode(np.frombuffer(bin_, "u1", v["byteLength"], v.get("byteOffset", 0)), 1)[..., ::-1]
if max(wood.shape) > 1024:
    wood = cv2.resize(wood, (1024, 1024 * wood.shape[0] // wood.shape[1]), interpolation=cv2.INTER_AREA)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "radio.npz")
np.savez_compressed(out, v=V, i=I, wood=wood, names=[m[0] for m in mats], color=np.array([m[1] for m in mats], "f4"), metal=np.array([m[2] for m in mats], "f4"), rough=np.array([m[3] for m in mats], "f4"), kind=np.array([m[4] for m in mats], "i4"))
print("삼각형", len(I) // 3, "파일", os.path.getsize(out) // 1024, "KB", wood.shape)
