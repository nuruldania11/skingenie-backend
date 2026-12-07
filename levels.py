"""Tukar skor model (softmax) kepada LEVEL yang lebih jujur + ayat ringkasan.

PENTING: skor softmax BUKAN severity sebenar. Level di sini ialah heuristik
untuk paparan. Laras nilai ambang selepas ujian dengan gambar sebenar.
"""

NOTICEABLE_MIN = 0.45    # >= ini  -> "noticeable"
MILD_MIN = 0.27          # >= ini  -> "mild", di bawah -> "minimal" (5 kelas: rata = 0.20)
CLOSE_CALL_MARGIN = 0.15  # beza top1 - top2 di bawah ini = keputusan tak pasti


# Concern tertentu perlukan bukti LEBIH KUAT sebelum dilaporkan (kurangkan false positive).
# Wrinkles paling kerap salah bunyi (tekstur kulit/CLAHE nampak macam garis halus).
# Format: label -> (ambang mild, ambang noticeable)
LABEL_THRESHOLDS = {"wrinkles": (0.60, 0.80)}


def thresholds(label=None):
    return LABEL_THRESHOLDS.get(label, (MILD_MIN, NOTICEABLE_MIN))


def to_level(score, label=None):
    mild_min, noticeable_min = thresholds(label)
    if score >= noticeable_min:
        return "noticeable"
    if score >= mild_min:
        return "mild"
    return "minimal"


def rank_concerns(probs, labels):
    """probs: array [C]; labels: {idx: name}. Pulang senarai tersusun (tertinggi dulu)."""
    ranked = [
        {
            "label": labels[i],
            "score": round(float(s), 4),
            "percent": int(round(float(s) * 100)),
            "level": to_level(float(s), labels[i]),
        }
        for i, s in enumerate(probs)
    ]
    ranked.sort(key=lambda c: c["score"], reverse=True)
    return ranked


def overall_summary(ranked):
    top = ranked[0]
    if top["level"] == "minimal":
        return (f"Skin looks fairly even. Only minor signs of {top['label']} "
                f"({top['percent']}%).")
    others = [r for r in ranked[1:] if r["level"] != "minimal"][:2]
    text = f"Strongest signal: {top['label']} ({top['level']})."
    if others:
        text += " Also: " + ", ".join(f"{r['label']} ({r['level']})" for r in others) + "."
    return text + " These are AI estimates from your photo, not a diagnosis."
