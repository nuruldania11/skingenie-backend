"""Analisis kulit mengikut zon muka (dahi, pipi, hidung, dagu).

Cara kerja (tanpa API luar):
1. Cari muka guna OpenCV Haar cascade (kalau tak jumpa, anggap seluruh gambar ialah muka).
2. Bahagikan muka kepada zon ikut nisbah tetap.
3. Jalankan model concern (CNN) pada setiap zon (satu batch).
4. Tukar skor kepada LEVEL (minimal / mild / noticeable) + REASONING berasaskan templat
   supaya setiap keputusan boleh dijelaskan (explainable).

PENTING: model dilatih pada gambar muka penuh, bukan potongan zon. Hasil per zon
ialah ANGGARAN dan belum disahkan dengan data berlabel per zon.
"""
import base64
import io

import cv2
import numpy as np
from PIL import Image

from levels import CLOSE_CALL_MARGIN, rank_concerns, thresholds

# nama, (x0, y0, x1, y1) relatif kepada kotak muka (x, y, w, h)
ZONES = [
    ("forehead", "Forehead", (0.15, -0.18, 0.85, 0.20)),
    ("left_cheek", "Left cheek", (0.02, 0.42, 0.38, 0.82)),
    ("right_cheek", "Right cheek", (0.62, 0.42, 0.98, 0.82)),
    ("nose", "Nose", (0.36, 0.36, 0.64, 0.70)),
    ("chin", "Chin", (0.25, 0.78, 0.75, 1.00)),
]

MAX_CONCERNS_PER_ZONE = 3

# Garis halus jarang/sukar dinilai pada zon tertentu (hidung, dagu), dan crop kecil
# yang di-upscale mudah nampak macam "garis". Skor wrinkles didarab faktor ini.
ZONE_WRINKLE_FACTOR = {
    "forehead": 1.0,
    "left_cheek": 0.5,
    "right_cheek": 0.5,
    "nose": 0.1,
    "chin": 0.3,
}

PHRASE = {
    "acne": "acne-like breakouts",
    "blackheads": "clogged pores or blackheads",
    "dark spots": "dark spots or uneven tone",
    "pores": "enlarged pores",
    "wrinkles": "fine lines",
}

ZONE_HINT = {
    "forehead": "The forehead is part of the T-zone, where oil is often higher.",
    "nose": "The nose usually has more oil, so pores and blackheads are common here.",
    "chin": "The chin area is often affected by oil and hormonal changes.",
    "left_cheek": "Cheeks are usually drier and more exposed to the sun.",
    "right_cheek": "Cheeks are usually drier and more exposed to the sun.",
}

# Concern yang LAZIM pada zon tu (untuk semakan konteks sahaja, TIDAK ubah skor)
ZONE_TYPICAL = {
    "forehead": {"acne", "blackheads", "pores", "wrinkles"},
    "nose": {"blackheads", "pores", "acne"},
    "chin": {"acne", "blackheads", "dark spots"},
    "left_cheek": {"dark spots", "pores", "acne", "wrinkles"},
    "right_cheek": {"dark spots", "pores", "acne", "wrinkles"},
}

METHOD_STEPS = [
    "Find your face in the photo (OpenCV face detector).",
    "Split the face into 5 zones using fixed face proportions: forehead, both cheeks, nose and chin.",
    "Apply contrast enhancement (CLAHE) and let the CNN score each zone separately.",
    "Turn each score into a level: minimal (below 35%), mild (35-60%), noticeable (60% and above). Fine lines need stronger evidence (60% / 80%) because they are easily mistaken for skin texture.",
    "Reduce fine-line scores where they are unlikely: by age group, and on areas such as the nose and chin.",
    "Explain the result using the scores, the zone's typical skin behaviour and how close the scores are.",
]

# Cascade muka dibenamkan dalam fail ini (tak bergantung pada cv2.data yang kadang-kadang tiada)
_CASCADE_B64 = (
    "eNq8vVuzHcd5pnnPX7FHN9M9Q0J5PnSz1SHL7hlFeCSHrOmOuXJAxKa4Y0CADYCS9e/nfb5atbCqKmVrqlKiQxYE7kOtrMwvv8N7"
    "+Pq//uv3b5/+8Pzh48v7d//lJ/6V+8l//dkXX/8vX331xZP++e2H5+evfvf64/Obp+D+Nbin3z+/+/T2+en1m9e/e//+46enbz+8"
    "f/fp9dunb19/8/z05vnT8zef3n94Zd/7iw/Prz/pG3/3p6ffvH559/zh6R9fnt999/rDp1dffPHTv9I/X+hX//L/+qdf/+a3P//V"
    "b//T02/+4ed///R3//Dffv2bf3j6+1//j1/9469//ve//NX/8eXTL379T/+P/eGXv/rn3/78H/9Rf3769W+e/u9/1h9e8UP+7k9P"
    "b97/8d3b96/fvLz7/ZdP37z/4U/2h5d3H/WB3+rPT+8/PP34kT98+u756eP7bz/98fWH56c/vf/x6fXvtXBPn97r37x8fHr78s3z"
    "u4/PLMsvv7V//+b907v3n8Zf9uX6b9fff/+dX+oH8BzLL37e/Fo9tK366J9fvvv0/Farbz/+6ef80u/1Hg9f/9/0c3/9w/O7p39+"
    "/+MHvc9fvP/+hx8/6cX99xe2h37C7z68/vAn/aJf6Ck+vPz+u09P/+EX/1Fbw7kvb7/lF+8//PD+w+tP+vovn/TMT/ZlH58+PH98"
    "/vCH5zdahN9+9/LhzdMP2gh/so9z+wrW7ocP73945u/ff8une/nA9/2gTfXyh+cnLYf2KW/nN89vXj5++vDyux/5PU+v372x9Xh5"
    "p+WwJ+dvfvfyTg/79O37D99//PLpjy+fvmPd+O/3P356+v79m5dvX75ZHvSL5Zc/f/j+5RNbVo/xh5c3+sOn715/smX+9v3bt+//"
    "yLv+5v27Ny981/LE3z9/+k+28v/b7qn+1498iNvzfPP+jb70Rx2YD8+fdBjsZ+oI/eH58wrwzvWKvlxey21H6Dv0Ux5/57s3uwfS"
    "L/3m7euX758/vPpzD6Jf+LAa64PoU7758Zvnv86zPN0+5Jv33/zIZrOFXn6cvu2nehPv9a8/PH2vGPHh5fXbj58X3V6Vfe/Dp1g/"
    "22/19+9ef//Moxx2nH7an+zo/O6ZDfGGo/X87s37D9oc+o36Dd+//2S7TB/808flcd7o92tjEsq+Xz7q/Sivm4UtyG7Rd76whz6w"
    "Td4tG+bjx9vT/XbzrS8PH0gRkI/zeXW/e/9Wv3VZQK3n8iH1lE8/ea2X9fEn/AvtyXd/enr+1x90Aj7y9C/f//D2heV5/eHD63ef"
    "Xp4/Ehi+efvjEqD0E+yjv33RJraP/qX91tu3ffHwfaydXtE33+l/vv7dy9sXHTge5duXT+/4ZdokT6/tgL588+Pb11q4H7XEWkM+"
    "2P0Vc5R/+U6/8+n5D3rBTx+/47jzK4/vRT9w8zn1ft6+vP7d2+fld+mDvnn5oGOuDffy7vZHPpyWj+vly+UN8Ifnf33WB9JW/vL2"
    "Qz8+/88f9UX6l09vXn//+vfPeq3/4d9ZF72Zb378YEHQDumPv/v46eWTQt3T79+/f2OrTbTSCfj4n794evv+oy3ZjxabX396/eVt"
    "M2m9Pv5n/vw7rgFW7kWf/MOHH3/gQ/9HveY/amn0lK/ZjF/YGlu4sv3w/oOFOdbBXoFi1HfPdiZ0dGy1XrMKHIFvPj182Rf8Rq3i"
    "p4eP+fTu+fdvX3Q5f2Mb3Y7WH18+Pv9HvbIXu6Jelt/7Rx0QdvT7b7+wV0XYtFj7sHe/tBf69PKtrvk/vHCMlmj8pD3w8eW2X2zZ"
    "vvnutuavvvjqK6UNCt7vvvnDv3zU0+kv9RffvP74zWuFvk9/+uH5X17e/JefLF/x1e3vv9JO0o/89uX5w09+9rXuuN8//1Zf+bO/"
    "+/Wv//m3X//081/opH79rdIJvTT73//nz3/+m69/+vg3fIUuDJ2unwX39U9vf+Rv//jy5tN39pfLn/g7+8n/9PrD6+8//syiwNff"
    "v/7X//H8+v/9xfsf3336mXf9659u/ub2MJ+/ZX2c/Q/5xetPy3c4+wn3/3l/2ocfYT/yVz9+bw93/x/3f7P+1H/52e2m3j5k3D3i"
    "+kXLqn2nsEGY+Vl8lV3pITrfWyvOl/b8lfPr4t6/bP3uP/Lz7m/l48/uScLnx7D/ZTv93eu3v9LN9vFnm1TCPXn9J72KoYYYeuop"
    "5qol1e+NT1/5p6+CvsC/iq4Wrwdy0bVQctW/Dl//9M/+3K/fPr/+9r+/fvvj/tfFVy02350rscWkPyR+0lN71UsOuTTvfGuhx8zn"
    "3nxneFX09z65knrtOcewLM3Db/r6p/9ydgnCU34VUkz6iC1453JMPFm6LUHUCqVco+PBQwglFZYgnlkCpe3BlxJdyPqDPojjg+iv"
    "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"
)

_cascades = None


def _get_cascades():
    global _cascades
    if _cascades is not None:
        return _cascades
    import os
    import tempfile
    import zlib
    out = []
    try:
        path = os.path.join(tempfile.gettempdir(), "skingenie_face_alt2.xml")
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(zlib.decompress(base64.b64decode("".join(_CASCADE_B64))))
        cas = cv2.CascadeClassifier(path)
        if not cas.empty():
            out.append(cas)
    except Exception as e:
        print(f"[DEBUG] Cascade dibenamkan gagal dimuat: {e}")
    try:
        cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if not cas.empty():
            out.append(cas)
    except Exception:
        pass
    _cascades = out
    print(f"[DEBUG] Face detector dimuat: {len(out)} cascade")
    return out


def find_face(rgb):
    """Pulangkan (x, y, w, h, found). found=False -> anggaran muka di tengah gambar."""
    h, w = rgb.shape[:2]
    # kecilkan untuk pengesanan (lebih laju & stabil), skala semula selepas jumpa
    sc = 900.0 / max(h, w) if max(h, w) > 900 else 1.0
    small = cv2.resize(rgb, (int(w * sc), int(h * sc))) if sc != 1.0 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    sh, sw = gray.shape[:2]
    eq = cv2.equalizeHist(gray)
    try:
        for cas in _get_cascades():
            for g in (gray, eq):
                for scale, neigh in ((1.1, 5), (1.05, 3), (1.05, 2)):
                    faces = cas.detectMultiScale(
                        g, scaleFactor=scale, minNeighbors=neigh,
                        minSize=(max(40, sw // 10), max(40, sh // 10)),
                    )
                    if len(faces) > 0:
                        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                        return (int(x / sc), int(y / sc), int(fw / sc), int(fh / sc), True)
    except Exception as e:
        print(f"[DEBUG] Face detector gagal ({e})")
    # tak jumpa: anggar muka di tengah-tengah bingkai (macam panduan kamera)
    fw = int(min(w * 0.62, h * 0.5))
    fx = int((w - fw) / 2)
    fy = int(h * 0.26)
    return fx, fy, fw, fw, False


# ---------------------------------------------------------------------------
# Zon tepat guna face landmark (MediaPipe FaceMesh, 468 titik). Kalau mediapipe
# tak dipasang / tak jumpa muka -> jatuh balik ke Haar + kotak nisbah tetap.
#   pip install mediapipe==0.10.14   (Python 3.8-3.12)
# ---------------------------------------------------------------------------
import math

_mesh = None
_mesh_kind = None
_mesh_failed = False
MODEL_FILE = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


def _get_mesh():
    """Cuba MediaPipe lama (solutions) dulu, kalau tiada guna Tasks API
    (perlu fail face_landmarker.task dalam folder backend)."""
    global _mesh, _mesh_kind, _mesh_failed
    if _mesh is not None or _mesh_failed:
        return _mesh
    try:
        import mediapipe as mp
        if hasattr(mp, "solutions"):
            _mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1,
                refine_landmarks=True, min_detection_confidence=0.3)
            _mesh_kind = "legacy"
        else:
            import os
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE)
            if not os.path.exists(path):
                try:  # muat turun automatik sekali sahaja
                    import urllib.request
                    print("[DEBUG] Memuat turun face_landmarker.task ...")
                    urllib.request.urlretrieve(MODEL_URL, path)
                except Exception as de:
                    print(f"[DEBUG] Muat turun gagal: {de}")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{MODEL_FILE} tiada. Muat turun: {MODEL_URL} dan letak sebelah zones.py")
            opts = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=path),
                num_faces=1, min_face_detection_confidence=0.3)
            _mesh = vision.FaceLandmarker.create_from_options(opts)
            _mesh_kind = "tasks"
        print(f"[DEBUG] MediaPipe aktif ({_mesh_kind})")
    except Exception as e:
        _mesh_failed = True
        print(f"[DEBUG] MediaPipe tak tersedia ({e}); zon TIDAK dikira")
    return _mesh


def _landmarks(rgb):
    mesh = _get_mesh()
    if mesh is None:
        return None
    if _mesh_kind == "legacy":
        res = mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        return [(p.x, p.y) for p in res.multi_face_landmarks[0].landmark]
    import mediapipe as mp
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = mesh.detect(img)
    if not res.face_landmarks:
        return None
    return [(p.x, p.y) for p in res.face_landmarks[0]]


def _ellipse(c, rx, ry, ang, n=24):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = rx * np.cos(t), ry * np.sin(t)
    ca, sa = math.cos(ang), math.sin(ang)
    return np.stack([c[0] + x * ca - y * sa, c[1] + x * sa + y * ca], 1)


def mesh_zones(rgb):
    """Pulangkan ({zid: poligon piksel}, (x0,y0,x1,y1) muka) atau None."""
    try:
        L = _landmarks(rgb)
        if L is None:
            return None
        H, W = rgb.shape[:2]
        pt = lambda i: np.array([L[i][0] * W, L[i][1] * H])

        def hull(ids, shift=None):
            pts = np.array([pt(i) for i in ids], np.float32)
            if shift is not None:
                pts = np.concatenate([pts, pts + shift])
            return cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)

        fw = float(np.linalg.norm(pt(454) - pt(234)))
        fh = float(np.linalg.norm(pt(152) - pt(10)))
        d = pt(454) - pt(234)
        ang = math.atan2(d[1], d[0])
        up = np.array([math.sin(ang), -math.cos(ang)]) * 0.22 * fh  # ke atas mengikut condong muka

        forehead = hull([67, 109, 10, 338, 297, 103, 54, 332, 284], shift=up)
        brow = hull([70, 63, 105, 66, 107, 336, 296, 334, 293, 300])
        forehead = cv2.convexHull(np.concatenate([forehead, brow]).astype(np.float32)).reshape(-1, 2)

        zones = {
            "forehead": forehead,
            "left_cheek": _ellipse(pt(205) + np.array([-0.02 * fw, 0]), 0.21 * fw, 0.15 * fh, ang),
            "right_cheek": _ellipse(pt(425) + np.array([0.02 * fw, 0]), 0.21 * fw, 0.15 * fh, ang),
            "nose": hull([6, 197, 195, 5, 4, 1, 129, 358, 98, 327, 64, 294]),
            "chin": hull([17, 84, 314, 200, 199, 175, 152, 148, 176, 149, 377, 400, 378, 210, 430,
                          136, 365, 172, 397]),
        }
        oval = np.array([pt(i) for i in (10, 234, 152, 454)])
        box = (float(oval[:, 0].min()), float(oval[:, 1].min() - 0.16 * fh),
               float(oval[:, 0].max()), float(oval[:, 1].max()))
        return zones, box
    except Exception as e:
        print(f"[DEBUG] FaceMesh gagal ({e})")
        return None



def haar_zones(face):
    """Zon anggaran (poligon) berdasarkan kotak muka Haar. Kurang tepat dari landmark."""
    fx, fy, fw, fh = face
    def E(cx, cy, rx, ry, n=22):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.stack([fx + (cx + rx * np.cos(t)) * fw, fy + (cy + ry * np.sin(t)) * fh], 1)
    return {
        "forehead": E(0.50, -0.02, 0.34, 0.15),
        "left_cheek": E(0.17, 0.68, 0.16, 0.17),
        "right_cheek": E(0.83, 0.68, 0.16, 0.17),
        "nose": E(0.50, 0.58, 0.11, 0.20),
        "chin": E(0.50, 0.96, 0.24, 0.10),
    }


def photo_quality(rgb, box):
    """Amaran ringkas supaya user tahu kalau gambar kurang sesuai."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    warns = []
    if x1 - x0 < 40 or y1 - y0 < 40:
        return ["Your face is too small in the photo. Move closer."]
    crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    crop = cv2.resize(crop, (200, 200))
    mean = float(crop.mean())
    if mean < 70:
        warns.append("The photo is too dark. Face a window or a light.")
    elif mean > 200:
        warns.append("The photo is too bright or overexposed.")
    if cv2.Laplacian(crop, cv2.CV_64F).var() < 25:
        warns.append("The photo looks blurry. Hold the phone steady.")
    if (x1 - x0) / W < 0.22:
        warns.append("Your face is small in the frame. Move closer.")
    return warns



def _thumb_b64(rgb_crop, size=96):
    # potong segi empat sama dari tengah dulu, supaya tak stretch/penyek
    h, w = rgb_crop.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    sq = rgb_crop[y0:y0 + s, x0:x0 + s]
    img = Image.fromarray(sq).resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _describe(zid, name, concerns):
    if not concerns:
        return (f"No clear concern was detected on the {name.lower()}. "
                "The skin here looks fairly even.")
    phrases = [PHRASE[c["label"]] for c in concerns[:2]]
    if len(phrases) == 1:
        body = f"The {name.lower()} shows possible {phrases[0]}."
    else:
        body = (f"The {name.lower()} shows possible {phrases[0]} "
                f"and {phrases[1]}.")
    return f"{body} {ZONE_HINT.get(zid, '')}".strip()


def _zone_confidence(ranked):
    top, second = ranked[0]["score"], ranked[1]["score"]
    margin = top - second
    if ranked[0]["level"] == "noticeable" and margin >= 0.25:
        return "high"
    if top >= 0.45 or margin >= CLOSE_CALL_MARGIN:
        return "medium"
    return "low"


def _reasoning(zid, name, ranked, crop_hw, face_found, wrinkle_factor=1.0, wrinkle_raw=0.0):
    """Senarai alasan (templat) kenapa zon ni dapat keputusan tu."""
    top, second = ranked[0], ranked[1]
    margin = top["score"] - second["score"]
    h, w = crop_hw
    lname = name.lower()
    pts = [f"Area checked: the {lname}, cut from your photo ({w}x{h} px)."]
    if min(h, w) < 80:
        pts.append("This crop is small, so fine details may be lost. "
                   "A closer, sharper photo gives better results.")
    pts.append("AI scores here: " + ", ".join(
        f"{r['label']} {r['percent']}%" for r in ranked[:3]) + ".")

    mild_min, noticeable_min = thresholds(top["label"])
    if top["level"] == "noticeable":
        pts.append(f"{top['label'].capitalize()} scored {top['percent']}%, above the "
                   f"{int(noticeable_min * 100)}% line we use for a noticeable concern.")
    elif top["level"] == "mild":
        pts.append(f"{top['label'].capitalize()} scored {top['percent']}%, between "
                   f"{int(mild_min * 100)}% and {int(noticeable_min * 100)}%, "
                   "so it is reported as mild.")
    else:
        pts.append(f"The highest score ({top['label']}, {top['percent']}%) is below "
                   f"{int(mild_min * 100)}%, so no concern is reported for this area.")

    if wrinkle_factor < 1.0 and wrinkle_raw >= 0.35:
        pts.append(f"Fine lines are hard to judge on the {lname} and are often confused "
                   "with skin texture, so the wrinkle score was lowered here to avoid a false alarm.")

    if top["level"] != "minimal":
        if margin < CLOSE_CALL_MARGIN:
            pts.append(f"{top['label'].capitalize()} and {second['label']} scored close "
                       "together, so treat this as a rough estimate.")
        if top["label"] in ZONE_TYPICAL.get(zid, set()):
            pts.append(f"Context check: {top['label']} is a common concern on the "
                       f"{lname}, which fits this result.")
        else:
            pts.append(f"Context check: {top['label']} is less common on the {lname}, "
                       "so this may be a false reading.")

    if not face_found:
        pts.append("Your face was not detected automatically, so zones were placed "
                   "assuming your face fills the photo.")
    return pts


def landmark_zones(pts, W, H):
    """Zon dari titik muka ML Kit (mata, hidung, mulut, pipi). pts: nisbah 0-1.
    Pulangkan {zid: poligon piksel} atau None kalau titik tak cukup."""
    try:
        P = {k: np.array([float(v[0]) * W, float(v[1]) * H]) for k, v in pts.items()}
        if not all(k in P for k in ("eye_a", "eye_b", "nose", "mouth")):
            return None
        ea, eb = sorted([P["eye_a"], P["eye_b"]], key=lambda p: p[0])  # kiri gambar dulu
        ec = (ea + eb) / 2
        d = float(np.linalg.norm(eb - ea))
        if d < 12:
            return None
        ang = math.atan2(eb[1] - ea[1], eb[0] - ea[0])
        right = np.array([math.cos(ang), math.sin(ang)])
        down = np.array([-math.sin(ang), math.cos(ang)])
        nb, mb = P["nose"], P["mouth"]
        nlen = float(np.linalg.norm(nb - ec))
        cheeks = sorted([P[k] for k in ("cheek_a", "cheek_b") if k in P], key=lambda p: p[0])
        if len(cheeks) == 2:
            lc, rc = cheeks
        else:
            lc = ea + down * 0.85 * d - right * 0.12 * d
            rc = eb + down * 0.85 * d + right * 0.12 * d
        return {
            "forehead": _ellipse(ec - down * 0.72 * d, 0.78 * d, 0.30 * d, ang),
            "left_cheek": _ellipse(lc - right * 0.06 * d, 0.34 * d, 0.36 * d, ang),
            "right_cheek": _ellipse(rc + right * 0.06 * d, 0.34 * d, 0.36 * d, ang),
            "nose": _ellipse(ec + (nb - ec) * 0.62, 0.27 * d, max(0.46 * nlen, 0.2 * d), ang),
            "chin": _ellipse(mb + down * 0.36 * d, 0.46 * d, 0.20 * d, ang),
        }
    except Exception as e:
        print(f"[DEBUG] landmark_zones gagal ({e})")
        return None


def analyze_zones(pil_img, preprocess_pil, predict_batch, labels, hint_box=None, global_probs=None, hint_pts=None):
    """pil_img: PIL RGB (sudah exif_transpose).
    preprocess_pil(img)->array(224,224,3) selepas CLAHE.
    predict_batch(np.ndarray[N,224,224,3])->np.ndarray[N,C].
    labels: {idx: label}."""
    rgb = np.array(pil_img.convert("RGB"))
    H, W = rgb.shape[:2]
    mz = mesh_zones(rgb)
    polys = {}
    crops, metas = [], []
    if mz is not None:
        found = True
        zpolys, (bx0, by0, bx1, by1) = mz
        fx, fy = int(max(0, bx0)), int(max(0, by0))
        fw, fh = int(min(W, bx1) - fx), int(min(H, by1) - fy)
        for zid, name, _box in ZONES:
            poly = zpolys.get(zid)
            if poly is None:
                continue
            x0 = int(max(0, poly[:, 0].min())); x1 = int(min(W, poly[:, 0].max()))
            y0 = int(max(0, poly[:, 1].min())); y1 = int(min(H, poly[:, 1].max()))
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = rgb[y0:y1, x0:x1]
            crops.append(preprocess_pil(Image.fromarray(crop)))
            metas.append((zid, name, crop, (x0, y0, x1, y1)))
            polys[zid] = [[round(float(px) / W, 4), round(float(py) / H, 4)] for px, py in poly]
            polys[zid + "_c"] = [round(float(poly[:, 0].mean()) / W, 4), round(float(poly[:, 1].mean()) / H, 4)]
    else:
        if hint_box is not None:
            # kotak muka dari ML Kit (app) -> lebih tepat dari Haar, tahan cermin mata
            fx = int(hint_box[0] * W); fy = int(hint_box[1] * H)
            fw = int((hint_box[2] - hint_box[0]) * W); fh = int((hint_box[3] - hint_box[1]) * H)
            found = True
            print("[DEBUG] Guna kotak muka dari app (ML Kit)")
        else:
            fx, fy, fw, fh, found = find_face(rgb)
        hz = landmark_zones(hint_pts, W, H) if hint_pts else None
        if hz is not None:
            print("[DEBUG] Zon dari titik muka ML Kit (mata/hidung/mulut/pipi)")
        else:
            hz = haar_zones((fx, fy, fw, fh))
        for zid, name, _box in ZONES:
            poly = hz[zid]
            x0 = int(max(0, poly[:, 0].min())); x1 = int(min(W, poly[:, 0].max()))
            y0 = int(max(0, poly[:, 1].min())); y1 = int(min(H, poly[:, 1].max()))
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = rgb[y0:y1, x0:x1]
            crops.append(preprocess_pil(Image.fromarray(crop)))
            metas.append((zid, name, crop, (x0, y0, x1, y1)))
            pp = np.clip(poly, [0, 0], [W - 1, H - 1])
            polys[zid] = [[round(float(px) / W, 4), round(float(py) / H, 4)] for px, py in pp]
            polys[zid + "_c"] = [round(float(pp[:, 0].mean()) / W, 4), round(float(pp[:, 1].mean()) / H, 4)]

    if not crops:
        return {"face_found": found, "zones": [], "method": METHOD_STEPS}

    probs = np.array(predict_batch(np.stack(crops, axis=0)), dtype=np.float64).copy()
    # Model dilatih pada muka penuh; patch zon yang di-zoom beri skor terlalu tinggi.
    # Campur dengan skor keseluruhan supaya zon selari dengan keputusan utama.
    if global_probs is not None:
        g = np.asarray(global_probs, dtype=np.float64).reshape(1, -1)
        if g.shape[1] == probs.shape[1]:
            probs = 0.6 * probs + 0.4 * g
    wr_idx = [i for i, l in labels.items() if l == "wrinkles"]
    zfactors, wraw = [], []
    for k, (zid, *_rest) in enumerate(metas):
        f = ZONE_WRINKLE_FACTOR.get(zid, 1.0)
        zfactors.append(f)
        wraw.append(max((probs[k, wi] for wi in wr_idx), default=0.0))
        for wi in wr_idx:
            probs[k, wi] *= f

    zones = []
    for (zid, name, crop, (x0, y0, x1, y1)), p, zf, wr in zip(metas, probs, zfactors, wraw):
        ranked = rank_concerns(p, labels)
        concerns = [r for r in ranked if r["level"] != "minimal"][:MAX_CONCERNS_PER_ZONE]
        level = concerns[0]["level"] if concerns else "clear"
        zones.append({
            "id": zid,
            "name": name,
            "status": "concern" if concerns else "clear",
            "level": level,
            "concerns": concerns,
            "top_signal": ranked[0],
            "text": _describe(zid, name, concerns),
            "reasoning": {
                "confidence": _zone_confidence(ranked),
                "points": _reasoning(zid, name, ranked, crop.shape[:2], found, zf, wr),
            },
            "thumb": _thumb_b64(crop),
            "cx": polys[zid + "_c"][0] if (zid + "_c") in polys else round(((x0 + x1) / 2) / W, 4),
            "cy": polys[zid + "_c"][1] if (zid + "_c") in polys else round(((y0 + y1) / 2) / H, 4),
            "poly": polys.get(zid, []),
            "scores": {labels[i]: round(float(s), 3) for i, s in enumerate(p)},
        })
    return {
        "face_found": found,
        "landmarks": mz is not None,
        "status": "precise" if (mz is not None or (hint_pts and landmark_zones(hint_pts, W, H) is not None)) else "estimate",
        "warnings": (photo_quality(rgb, (fx, fy, fx + fw, fy + fh)) + (
            [] if (mz is not None or found) else
            ["We could not lock onto your face precisely, so zones are estimated. "
             "Face the camera straight on for sharper zones."])),
        "face_box": [round(fx / W, 4), round(fy / H, 4),
                     round((fx + fw) / W, 4), round((fy + fh) / H, 4)],
        "zones": zones,
        "method": METHOD_STEPS,
    }