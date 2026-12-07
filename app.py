from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from PIL import Image, ImageOps
import cv2
import io
import json
import os
from routine_engine import build_routine, _has_unwanted, PREGNANCY_EXCLUDE
try:
    from routine_engine import GOAL_TAGS
except ImportError:  # routine_engine versi lama
    GOAL_TAGS = {
        "clear acne": ["anti-acne", "oil-control"],
        "fade dark spots": ["brightening", "antioxidant"],
        "minimise pores": ["pore-minimizing"],
        "reduce wrinkles": ["anti-aging", "humectant"],
        "hydrate": ["humectant", "emollient"],
        "keep skin healthy": ["gentle-cleansing", "soothing", "non-comedogenic"],
    }


def _goals(raw):
    """Satu goal (string) atau beberapa (senarai / 'a,b') -> senarai huruf kecil."""
    if not raw:
        return []
    if isinstance(raw, str):
        raw = raw.split(",")
    return [str(g).strip().lower() for g in raw if str(g).strip()]
from zones import analyze_zones, find_face, _landmarks
from skin_cues import compute_cues, adjust_type, adjust_condition, skin_ratio, occlusion, glasses_from_landmarks
from levels import rank_concerns, overall_summary

app = Flask(__name__)
# Hugging Face guna proxy https: supaya link gambar produk jadi https://
from werkzeug.middleware.proxy_fix import ProxyFix
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
CORS(app)  # benarkan Flutter app call server ni

# ---- CONFIRMED dari cell output sebenar dalam notebook Colab ----
IMG_SIZE = (224, 224)
# PENTING: mesti SAMA dengan cara resize semasa training di Colab. NEAREST boleh
# hasilkan tekstur kasar yang nampak macam garis halus (false wrinkles).
RESIZE_METHOD = Image.BILINEAR

SKIN_TYPE_LABELS = {
    0: "combination",
    1: "dry",
    2: "normal",
    3: "oily"
}

SKIN_CONDITION_LABELS = {
    0: "acne",
    1: "blackheads",
    2: "dark spots",
    3: "pores",
    4: "wrinkles"
}
# -----------------------------------

# Model concern ada 5 kelas sahaja (tiada kelas "clear"), jadi dia sentiasa
# pilih satu. Kalau keyakinan paling tinggi di bawah nilai ni, kita anggap
# "tiada concern ketara". Laras nilai ni ikut ujian (0.50 - 0.75).
# Sekarang "clear" ditentukan oleh LEVEL (lihat levels.py): kalau skor teratas
# < MILD_MIN (0.35) -> label "clear". Laras nilai di levels.py.

# Wrinkles jarang pada umur muda. Skor "wrinkles" didarab dengan faktor ikut umur
# (prior umur). Kalau umur tak diketahui, guna faktor sederhana supaya tak terlalu
# mudah label wrinkles. TIDAK dinormalkan semula, supaya concern lain tak "naik"
# secara palsu. Ini HEURISTIK untuk kurangkan positif palsu, bukan pembetulan model.
AGE_WRINKLE_FACTOR = {"Under 20": 0.05, "20-29": 0.10, "30-39": 0.50, "40+": 1.0}
UNKNOWN_AGE_WRINKLE_FACTOR = 0.50


def apply_age_prior(probs, age):
    p = np.array(probs, dtype=np.float64).copy()
    factor = AGE_WRINKLE_FACTOR.get(age, UNKNOWN_AGE_WRINKLE_FACTOR)
    if factor >= 1.0:
        return p, False
    for i, name in SKIN_CONDITION_LABELS.items():
        if name == "wrinkles":
            p[..., i] *= factor
    return p, True

# Load kedua-dua model .h5 (guna model asal, elak isu convert TFLite)
class LiteModel:
    """Model .tflite (ringan, untuk server percuma). API sama macam Keras: predict(batch)."""
    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter  # server
        except ImportError:
            from tensorflow.lite import Interpreter  # laptop (ada TensorFlow)
        self.it = Interpreter(model_path=path, num_threads=2)
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.n = None

    def predict(self, x, verbose=0):
        x = np.asarray(x, dtype=np.float32)
        if self.n != x.shape[0]:
            self.it.resize_tensor_input(self.inp["index"], list(x.shape))
            self.it.allocate_tensors()
            self.n = x.shape[0]
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        return self.it.get_tensor(self.out["index"]).copy()


def load_skin_model(name):
    # Guna .tflite kalau ada (server); kalau tak, .h5 dengan TensorFlow (laptop)
    if os.path.exists(name + ".tflite"):
        print(f"[INFO] Load {name}.tflite (LiteRT)")
        return LiteModel(name + ".tflite")
    import tensorflow as tf
    print(f"[INFO] Load {name}.h5 (TensorFlow)")
    return tf.keras.models.load_model(name + ".h5")


skin_type_model = load_skin_model("skin_type_model_best")
skin_condition_model = load_skin_model("skin_condition_model_best")

# Load database produk skincare untuk recommendation engine
with open("products_db.json", "r", encoding="utf-8") as f:
    PRODUCTS_DB = json.load(f)


def clahe_preprocess(img_array):
    """CLAHE pada channel L dalam colour space LAB - SAMA PERSIS dengan
    fungsi yang dipakai semasa training di Colab (clipLimit=2.0,
    tileGridSize=(8,8)). Model expect input raw [0,255], preprocess_input
    EfficientNet adalah pass-through jadi tak perlu /255."""
    img_uint8 = np.clip(img_array, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out.astype(np.float32)


def _parse_pts(s):
    try:
        import json
        d = json.loads(s)
        out = {k: [float(v[0]), float(v[1])] for k, v in d.items()}
        return out if len(out) >= 4 else None
    except Exception:
        return None


def preprocess_image(image_bytes, face_box=None):
    """PENTING: model dilatih guna EfficientNet's preprocess_input (pass-through,
    expect raw pixel [0,255]) DAN CLAHE preprocessing pada setiap gambar.
    Kedua-dua kena dipadankan tepat di sini."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    if face_box is not None:
        # Analisis kulit muka sahaja: buang tudung/rambut/latar supaya keputusan
        # tak berubah ikut warna tudung atau latar belakang.
        W, H = img.size
        bw = (face_box[2] - face_box[0]) * W
        bh = (face_box[3] - face_box[1]) * H
        x0 = max(0, int(face_box[0] * W + 0.04 * bw)); x1 = min(W, int(face_box[2] * W - 0.04 * bw))
        y0 = max(0, int(face_box[1] * H - 0.06 * bh)); y1 = min(H, int(face_box[3] * H - 0.02 * bh))
        if x1 - x0 >= 64 and y1 - y0 >= 64:
            img = img.crop((x0, y0, x1, y1))
            print(f"[DEBUG] Analisis guna kawasan muka sahaja: {x1 - x0}x{y1 - y0}")
    arr = preprocess_pil(img)
    # TTA: purata ramalan gambar asal + versi cermin -> keputusan lebih stabil
    return np.stack([arr, arr[:, ::-1, :]], axis=0), np.array(img.convert("RGB"))


def preprocess_pil(img):
    """PIL RGB -> array (224,224,3) selepas resize + CLAHE (tanpa batch)."""
    img = img.convert("RGB").resize(IMG_SIZE, RESIZE_METHOD)
    arr = np.array(img, dtype=np.float32)  # raw range 0-255
    return clahe_preprocess(arr)


def run_inference(model, input_data):
    output = model.predict(input_data, verbose=0)
    return output.mean(axis=0)  # purata asal + cermin


def _parse_box(s):
    try:
        v = [float(x) for x in s.split(",")]
        if len(v) == 4 and 0 <= v[0] < v[2] <= 1.2 and 0 <= v[1] < v[3] <= 1.2:
            return v
    except Exception:
        pass
    return None


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image received. Use the key 'image' in form-data."}), 400

    file = request.files["image"]
    image_bytes = file.read()
    print(f"\n[DEBUG] Received image: {file.filename}, size: {len(image_bytes)} bytes")

    try:
        input_data, face_rgb = preprocess_image(image_bytes, _parse_box(request.form.get("face_box", "")))

        # ---- Pastikan gambar betul-betul MUKA (jangan analisis objek/skrin) ----
        full_rgb = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB"))
        # face_box dihantar app hanya bila ML Kit jumpa tepat satu muka
        has_face = _parse_box(request.form.get("face_box", "")) is not None
        lm_pts = None
        try:
            lm_pts = _landmarks(full_rgb)
            has_face = has_face or lm_pts is not None
        except Exception:
            pass
        if not has_face:
            has_face = bool(find_face(full_rgb)[4])
        ratio = skin_ratio(face_rgb)
        print(f"[DEBUG] Face check: landmarks/haar={has_face}, skin_ratio={ratio:.2f}")
        if not has_face or ratio < 0.15:
            return jsonify({
                "error": "No face detected. Please use a clear, front-facing photo of your face.",
                "error_code": "no_face",
            }), 422
        # cermin mata / rambut menutup dahi -> minta ambil semula
        if _parse_box(request.form.get("face_box", "")) is not None or lm_pts is not None:
            occ = occlusion(face_rgb)
            if lm_pts is not None and len(lm_pts) >= 400:
                g2, info = glasses_from_landmarks(full_rgb, lm_pts)
                occ["glasses"] = occ["glasses"] or g2
                occ.update({"lm_" + k: v for k, v in info.items()})
            print(f"[DEBUG] Occlusion: {occ}")
            if occ["glasses"]:
                return jsonify({
                    "error": "Glasses detected. Please remove your glasses and scan again.",
                    "error_code": "glasses",
                }), 422
            if occ["hair"]:
                return jsonify({
                    "error": "Your forehead is covered. Please move your hair away from your forehead and scan again.",
                    "error_code": "hair",
                }), 422
        cues = compute_cues(face_rgb)
        print(f"[DEBUG] Image cues: {cues}")
        print(f"[DEBUG] Preprocessed input shape: {input_data.shape}, mean pixel value: {input_data.mean():.4f}")

        # Skin type prediction
        type_output = run_inference(skin_type_model, input_data)
        print(f"[DEBUG] Skin type raw output: {type_output}")
        # gabung model + isyarat kilat (oily / combination)
        type_output = adjust_type(type_output, SKIN_TYPE_LABELS, cues)
        print(f"[DEBUG] Skin type adjusted: {type_output}")
        type_idx = int(np.argmax(type_output))
        type_label = SKIN_TYPE_LABELS.get(type_idx, "unknown")
        type_confidence = float(type_output[type_idx])

        # Skin condition prediction
        condition_output = run_inference(skin_condition_model, input_data)
        print(f"[DEBUG] Skin condition raw output: {condition_output}")
        age = request.form.get("age", "")
        condition_output, age_adjusted = apply_age_prior(condition_output, age)
        if age_adjusted:
            print(f"[DEBUG] Age prior applied (age={age}): {condition_output}")
        # gabung model + isyarat bintik merah / titik gelap (acne vs blackheads)
        condition_output = adjust_condition(condition_output, SKIN_CONDITION_LABELS, cues)
        print(f"[DEBUG] Skin condition adjusted: {condition_output}")
        ranked = rank_concerns(condition_output, SKIN_CONDITION_LABELS)
        top = ranked[0]
        # ada bukti jelas dalam gambar (bintik merah / titik gelap) -> jangan kata "clear"
        if top["level"] == "minimal" and max(cues.get("red_spots", 0), cues.get("dark_dots", 0)) >= 0.35:
            top["level"] = "mild"
        condition_label = "clear" if top["level"] == "minimal" else top["label"]
        condition_confidence = top["score"]
        print(f"[DEBUG] Concerns: " + ", ".join(
            f"{r['label']}={r['percent']}% ({r['level']})" for r in ranked))

        # Analisis per zon (anggaran). Kalau gagal, hasil utama tetap dipulangkan.
        zone_result = {"face_found": False, "zones": []}
        try:
            pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
            zone_result = analyze_zones(
                pil_img,
                preprocess_pil,
                lambda batch: apply_age_prior(skin_condition_model.predict(batch, verbose=0), age)[0],
                SKIN_CONDITION_LABELS,
                hint_box=_parse_box(request.form.get("face_box", "")),
                global_probs=condition_output,
                hint_pts=_parse_pts(request.form.get("face_pts", "")),
            )
            print(f"[DEBUG] Zones: face_found={zone_result['face_found']}, " +
                  ", ".join(f"{z['name']}={[c['label'] for c in z['concerns']] or 'clear'}" for z in zone_result['zones']))
        except Exception as ze:
            print(f"[DEBUG] Zone analysis failed: {ze}")

        return jsonify({
            "image_cues": cues,
            "zone_analysis": zone_result,
            "age_adjusted": age_adjusted,
            "skin_type": {
                "label": type_label,
                "confidence": round(type_confidence, 4),
                "all_scores": {
                    SKIN_TYPE_LABELS[i]: round(float(s), 4) for i, s in enumerate(type_output)
                }
            },
            "skin_condition": {
                "label": condition_label,
                "level": "clear" if top["level"] == "minimal" else top["level"],
                "summary": overall_summary(ranked),
                "concerns": ranked,
                "confidence": round(condition_confidence, 4),
                "all_scores": {
                    SKIN_CONDITION_LABELS[i]: round(float(s), 4) for i, s in enumerate(condition_output)
                }
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


PRODUCT_IMG_DIR = os.path.join(app.root_path, "static", "products")


def resolve_image_url(product):
    """Cari gambar produk. Keutamaan:
    1) field "image" dalam products_db.json kalau ia URL penuh (http...)
    2) fail static/products/<id>.jpg|jpeg|png|webp"""
    img = product.get("image")
    if isinstance(img, str) and img.startswith("http"):
        return img
    for ext in ("jpg", "jpeg", "png", "webp", "avif"):
        fname = f"{product['id']}.{ext}"
        if os.path.exists(os.path.join(PRODUCT_IMG_DIR, fname)):
            return request.host_url + f"static/products/{fname}"
    return None


def get_recommendations(skin_type, skin_condition, max_price=None, top_n=8,
                        unwanted=None, pregnant=False, concerns=None,
                        goals=None, age="", profile_skin_type=""):
    """Gabung SKIN ANALYSIS + SKIN PROFILE:
    - Skin analysis : skin_type (+2) dan concern utama skin_condition (+2)
    - Concern lain  : concern scan yang Mild/High + concern dalam profile (sehingga +1)
    - Profile       : skin goal (+0.5), umur 30+ & anti-aging (+0.25),
                      skin type yang user isi sendiri kalau lain dari scan (+0.25)
    - Tapisan       : unwanted ingredients & mod mengandung (dari profile)
    match_pct = markah / markah maksimum yang mungkin untuk user ni."""
    concerns = [c for c in (concerns or []) if c and c != skin_condition]
    goals = goals or []
    profile_skin_type = (profile_skin_type or "").lower()
    extra_type = bool(profile_skin_type) and profile_skin_type != skin_type
    old = age in ("30-39", "40+")
    max_pts = 4 + (1 if concerns else 0) + (0.5 if goals else 0) \
        + (0.25 if old else 0) + (0.25 if extra_type else 0)

    scored = []
    for product in PRODUCTS_DB:
        types = product.get("suitable_skin_types", [])
        conds = product.get("suitable_conditions", [])
        tags = product.get("functional_tags", [])
        matches_type = skin_type in types
        matches_condition = skin_condition in conds
        other = [c for c in concerns if c in conds]
        if not (matches_type or matches_condition or other):
            continue  # tiada padanan langsung dengan kulit user

        if max_price is not None and product.get("price_myr", 0) > max_price:
            continue
        if unwanted and _has_unwanted(product, unwanted):
            continue
        if pregnant and _has_unwanted(product, list(PREGNANCY_EXCLUDE)):
            continue

        pts, reasons = 0.0, []
        if matches_type:
            pts += 2
            reasons.append(f"Suits your {skin_type} skin (scan)")
        if matches_condition:
            pts += 2
            reasons.append(f"Targets {skin_condition} (scan)")
        if other:
            pts += len(other) / len(concerns)
            reasons.append("Also helps " + ", ".join(other))
        hit = [g for g in goals if any(t in tags for t in GOAL_TAGS.get(g, []))]
        if hit:
            pts += 0.5
            reasons.append("Supports your goal: " + ", ".join(hit))
        if old and "anti-aging" in tags:
            pts += 0.25
            reasons.append("Anti-ageing support for your age group")
        if extra_type and profile_skin_type in types:
            pts += 0.25
            reasons.append(f"Also fits the {profile_skin_type} skin in your profile")

        scored.append({
            **product,
            "match_pct": round(pts / max_pts * 100),
            "match_score": round(pts / max_pts * 4),
            "matches_type": matches_type,
            "matches_condition": matches_condition,
            "reasons": reasons,
            "image_url": resolve_image_url(product),
            "_pts": pts,
        })

    scored.sort(key=lambda p: p["_pts"], reverse=True)
    per_cat = {}
    result = []
    for p in scored:
        p.pop("_pts", None)
        c = p.get("category", "other")
        if per_cat.get(c, 0) < top_n:
            per_cat[c] = per_cat.get(c, 0) + 1
            result.append(p)
    return result


@app.route("/recommend", methods=["GET"])
def recommend():
    skin_type = request.args.get("skin_type", "").lower()
    skin_condition = request.args.get("skin_condition", "").lower()
    max_price = request.args.get("max_price", type=float)
    unwanted = [u.strip().lower() for u in request.args.get("unwanted", "").split(",") if u.strip()]
    pregnant = request.args.get("pregnant", "").lower() in ("1", "true", "yes")

    if not skin_type or not skin_condition:
        return jsonify({"error": "'skin_type' and 'skin_condition' query parameters are required."}), 400

    concerns = [c.strip().lower() for c in request.args.get("concerns", "").split(",") if c.strip()]
    goals = _goals(request.args.get("goal", ""))
    age = request.args.get("age", "")
    profile_skin_type = request.args.get("profile_skin_type", "").lower()

    results = get_recommendations(skin_type, skin_condition, max_price=max_price,
                                  unwanted=unwanted, pregnant=pregnant,
                                  concerns=concerns, goals=goals, age=age,
                                  profile_skin_type=profile_skin_type)

    return jsonify({
        "skin_type": skin_type,
        "skin_condition": skin_condition,
        "max_price": max_price,
        "count": len(results),
        "products": results
    })


@app.route("/routine", methods=["POST"])
def routine():
    """Bina skincare routine (pagi/malam) daripada profile pengguna.
    Rule-based, tiada ML. Lihat routine_engine.py."""
    profile = request.get_json(silent=True) or {}
    result = build_routine(PRODUCTS_DB, profile, resolve_image_url)
    return jsonify(result)


@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "SkinGenie backend is running"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)