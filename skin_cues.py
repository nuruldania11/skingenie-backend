"""Isyarat imej (computer vision) untuk BANTU model CNN.

Model CNN dilatih pada dataset; gambar selfie sebenar (cahaya, kamera phone)
lain sikit, jadi model cenderung:
  - beri skor RENDAH untuk oily / combination
  - keliru jerawat merah (acne) dengan blackheads

Fail ni kira 3 isyarat ringkas daripada kawasan kulit muka:
  1. shine_t   : kilat (specular highlight) di zon-T (dahi + hidung)
  2. shine_c   : kilat di pipi
  3. red_spots : bintik merah kecil (petanda jerawat meradang)
  4. dark_dots : titik gelap kecil di hidung (petanda blackheads)

Isyarat ni digunakan untuk MELARAS kebarangkalian model (bukan ganti model).
Semua nilai pelarasan ada dalam CONFIG di bawah, senang dilaras selepas UAT.
"""
import cv2
import numpy as np

CONFIG = {
    # pelarasan asas (model terlalu jarang pilih oily/combination pada selfie)
    "type_prior": {"oily": 1.35, "combination": 1.30, "normal": 0.85, "dry": 0.90},
    # kekuatan isyarat kilat
    "oily_gain": 1.6,
    "combo_gain": 1.4,
    "dry_shine_penalty": 0.6,
    "normal_shine_penalty": 0.45,
    # kekuatan isyarat bintik merah / titik gelap
    "acne_gain": 1.8,
    "blackhead_damp": 0.55,
    "blackhead_gain": 0.8,
}


def _skin_mask(rgb):
    """Topeng kulit (YCrCb) - buang rambut, tudung, latar, mata."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    m = ((cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 135)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # isi kawasan kulit terbesar (termasuk kilat putih & bintik di dalamnya)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        big = max(cnts, key=cv2.contourArea)
        m = np.zeros_like(m)
        cv2.drawContours(m, [big], -1, 1, -1)
    return m.astype(bool)


def skin_ratio(rgb):
    """Peratus piksel kulit dalam gambar (0-1). Rendah = mungkin bukan muka."""
    small = cv2.resize(rgb, (160, 160))
    return float(_skin_mask(small).mean())


def _shine(rgb, mask, thr):
    """Nisbah piksel kulit yang berkilat (terang + saturasi rendah)."""
    if mask.sum() < 50:
        return 0.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v = hsv[..., 2].astype(np.float32)
    s = hsv[..., 1].astype(np.float32)
    hi = (v >= thr) & (s <= 70) & mask
    return float(hi.sum()) / float(mask.sum())


def _spots(rgb, mask):
    """Kira bintik merah & titik gelap kecil (per 10k piksel kulit)."""
    if mask.sum() < 200:
        return 0.0, 0.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a = lab[..., 0], lab[..., 1]
    a_hp = a - cv2.GaussianBlur(a, (0, 0), 6)
    L_hp = L - cv2.GaussianBlur(L, (0, 0), 5)
    red = ((a_hp > 7) & mask).astype(np.uint8)
    Lmed = np.median(L[mask])
    dark = ((L_hp < -14) & (L < Lmed - 18) & (a_hp < 3) & mask).astype(np.uint8)

    def blobs(b, lo, hi):
        n, _, st, _ = cv2.connectedComponentsWithStats(b, 8)
        return int(sum(1 for i in range(1, n) if lo <= st[i, cv2.CC_STAT_AREA] <= hi))

    k = 10000.0 / float(mask.sum())
    return blobs(red, 6, 400) * k, blobs(dark, 3, 60) * k


def compute_cues(face_rgb):
    """face_rgb: crop muka (numpy RGB). Pulangkan dict isyarat 0..1."""
    img = cv2.resize(face_rgb, (300, int(300 * face_rgb.shape[0] / max(1, face_rgb.shape[1]))))
    h, w = img.shape[:2]
    mask = _skin_mask(img)
    # zon kasar: zon-T = jalur tengah atas (dahi + hidung); pipi = kiri/kanan tengah
    t = np.zeros_like(mask)
    t[int(h * 0.08):int(h * 0.30), int(w * 0.20):int(w * 0.80)] = True   # dahi
    t[int(h * 0.30):int(h * 0.68), int(w * 0.40):int(w * 0.60)] = True   # hidung
    c = np.zeros_like(mask)
    c[int(h * 0.42):int(h * 0.75), int(w * 0.08):int(w * 0.34)] = True
    c[int(h * 0.42):int(h * 0.75), int(w * 0.66):int(w * 0.92)] = True
    nose = np.zeros_like(mask)
    nose[int(h * 0.40):int(h * 0.70), int(w * 0.36):int(w * 0.64)] = True

    # ambang kilat relatif kepada kecerahan kulit seluruh muka
    v_all = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2][mask].astype(np.float32)
    thr = float(np.clip(np.percentile(v_all, 60) + 30, 195, 245)) if v_all.size else 230.0
    shine_t = _shine(img, mask & t, thr)
    shine_c = _shine(img, mask & c, thr)
    red, _ = _spots(img, mask & ~nose)
    _, dark = _spots(img, mask & nose)

    # tukar ke skala 0..1 (ambang anggaran; laras selepas UAT)
    def norm(x, lo, hi):
        return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))

    return {
        "shine_t": round(norm(shine_t, 0.02, 0.12), 3),
        "shine_c": round(norm(shine_c, 0.02, 0.10), 3),
        "red_spots": round(norm(red, 0.5, 3.0), 3),
        "dark_dots": round(norm(dark, 1.0, 6.0), 3),
        "skin_ratio": round(float(mask.mean()), 3),
    }


def adjust_type(probs, labels, cues):
    """probs: array skin type. labels: {idx: name}. Pulangkan probs baru (jumlah 1)."""
    p = np.array(probs, dtype=np.float64).copy()
    cfg = CONFIG
    st, sc = cues.get("shine_t", 0), cues.get("shine_c", 0)
    oily_cue = min(st, sc) * 0.5 + max(st, sc) * 0.5 if sc > 0.4 else st * 0.4
    combo_cue = max(0.0, st - sc) if st > 0.35 else 0.0
    for i, name in labels.items():
        f = cfg["type_prior"].get(name, 1.0)
        if name == "oily":
            f *= 1 + cfg["oily_gain"] * oily_cue
        elif name == "combination":
            f *= 1 + cfg["combo_gain"] * combo_cue
        elif name == "dry":
            f *= 1 - cfg["dry_shine_penalty"] * max(st, sc)
        elif name == "normal":
            f *= 1 - cfg["normal_shine_penalty"] * max(st, sc)
        p[i] *= max(f, 0.05)
    return p / p.sum()


def adjust_condition(probs, labels, cues):
    """Laras acne vs blackheads guna bintik merah / titik gelap. Tidak dinormal
    semula (skor ialah tahap, bukan kebarangkalian eksklusif)."""
    p = np.array(probs, dtype=np.float64).copy()
    cfg = CONFIG
    red, dark = cues.get("red_spots", 0), cues.get("dark_dots", 0)
    for i, name in labels.items():
        if name == "acne":
            # naikkan jerawat bila ada bintik merah; jangan lebih 0.95
            p[i] = min(0.95, p[i] + (1 - p[i]) * 0.55 * red * cfg["acne_gain"] / 1.8)
        elif name == "blackheads":
            damp = 1 - cfg["blackhead_damp"] * max(0.0, red - dark)
            p[i] = min(0.95, p[i] * damp * (1 + cfg["blackhead_gain"] * dark * 0.5))
    return p


# ---------------------------------------------------------------------------
# Halangan pada muka: cermin mata & rambut menutup dahi
# (geometri ikut kotak muka ML Kit: mata ~35-45% tinggi, dahi 5-25%)
# Ambang sengaja KETAT (tolak hanya bila jelas) supaya tudung biasa tak ditolak.
# ---------------------------------------------------------------------------
OCCLUSION = {
    "bridge_edge_min": 0.10,   # ketumpatan tepi di batang hidung antara mata
    "bridge_skin_max": 0.80,   # kulit di batang hidung (rendah = ada bingkai)
    "rim_edge_min": 0.09,      # tepi melintang di bawah kening (bingkai atas)
    "forehead_skin_min": 0.25, # dahi mesti nampak sekurang-kurangnya 25%
}


def occlusion(face_rgb):
    img = cv2.resize(face_rgb, (240, int(240 * face_rgb.shape[0] / max(1, face_rgb.shape[1]))))
    h, w = img.shape[:2]
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    skin = (cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 135)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 60, 140) > 0
    sobel_y = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))

    def box(y0, y1, x0, x1):
        return slice(int(h * y0), int(h * y1)), slice(int(w * x0), int(w * x1))

    br = box(0.32, 0.46, 0.43, 0.57)          # batang hidung antara dua mata
    bridge_edge = float(edges[br].mean())
    bridge_skin = float(skin[br].mean())
    rim = box(0.27, 0.33, 0.15, 0.85)          # jalur bawah kening (bingkai atas)
    rim_edge = float((sobel_y[rim] > 60).mean())
    fh = box(0.04, 0.22, 0.28, 0.72)           # dahi
    forehead_skin = float(skin[fh].mean())

    c = OCCLUSION
    glasses = (bridge_edge >= c["bridge_edge_min"] and bridge_skin <= c["bridge_skin_max"]) or \
              (rim_edge >= c["rim_edge_min"] and bridge_edge >= c["bridge_edge_min"] * 0.7)
    hair = forehead_skin < c["forehead_skin_min"]
    return {
        "glasses": bool(glasses),
        "hair": bool(hair),
        "bridge_edge": round(bridge_edge, 3),
        "bridge_skin": round(bridge_skin, 3),
        "rim_edge": round(rim_edge, 3),
        "forehead_skin": round(forehead_skin, 3),
    }


def glasses_from_landmarks(rgb, pts):
    """Lebih tepat: guna titik MediaPipe (0-1) untuk letak kawasan mata/batang hidung.
    Pulang (glasses: bool, info: dict)."""
    H, W = rgb.shape[:2]
    P = lambda i: np.array([pts[i][0] * W, pts[i][1] * H])
    try:
        li, ri, lo, ro = P(133), P(362), P(33), P(263)
        b1, b2 = P(168), P(6)
    except Exception:
        return False, {}
    ed = float(np.linalg.norm(ri - li)) or 1.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 130) > 0
    gy = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))

    def region(cx, cy, hw, hh):
        x0, x1 = int(max(0, cx - hw)), int(min(W, cx + hw))
        y0, y1 = int(max(0, cy - hh)), int(min(H, cy + hh))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        return slice(y0, y1), slice(x0, x1)

    mid = (b1 + b2) / 2
    br = region(mid[0], mid[1], 0.16 * ed, 0.14 * ed)
    bridge = float(edges[br].mean()) if br else 0.0
    # sisi luar mata (bingkai / tangkai cermin mata): garisan mendatar kuat
    outer = []
    for corner, sign in ((lo, -1), (ro, 1)):
        rg = region(corner[0] + sign * 0.28 * ed, corner[1], 0.16 * ed, 0.18 * ed)
        if rg:
            outer.append(float(((gy[rg] > 55) & (gy[rg] > gx[rg])).mean()))
    outer_min = min(outer) if len(outer) == 2 else 0.0
    glasses = bridge >= 0.07 or outer_min >= 0.12
    return bool(glasses), {"bridge_edge": round(bridge, 3), "outer_edge": round(outer_min, 3)}
