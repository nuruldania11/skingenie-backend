"""Rule-based skincare routine generator (no ML, fully explainable).

Input  : user profile (skin type, concerns, goal, age, pregnancy, unwanted ingredients)
Output : morning + evening steps. Each step has a best product, a match score
         (0-100), the reasons for the match, and alternatives.
The score is a rule-based *match score*, not a measure of accuracy.
"""

# active (canonical name) -> substrings dicari dalam key_ingredients.
# "retinol" mewakili SEMUA retinoid (retinal, adapalene, granactive retinoid...).
ACTIVE_KEYS = {
    "retinol": ["retinol", "retinal", "retinoid", "retinyl", "adapalene",
                "tretinoin", "hydroxypinacolone"],
    "salicylic acid": ["salicylic acid"],
    "bha": ["bha"],
    "aha": ["aha", "glycolic", "lactic acid", "mandelic"],
    "benzoyl peroxide": ["benzoyl peroxide"],
}
ACTIVE_SET = set(ACTIVE_KEYS)
PREGNANCY_EXCLUDE = {"retinol"}
PREGNANCY_CAUTION = {"salicylic acid", "bha", "aha", "benzoyl peroxide"}

# user-facing unwanted-ingredient name -> substrings to look for
UNWANTED_ALIASES = {
    "bha": ["bha", "salicylic acid"],
    "aha": ["aha"],
    "salicylic acid": ["salicylic acid"],
}

GOAL_TAGS = {
    "clear acne": ["anti-acne", "oil-control"],
    "fade dark spots": ["brightening", "antioxidant"],
    "minimise pores": ["pore-minimizing"],
    "reduce wrinkles": ["anti-aging", "humectant"],
    "hydrate": ["humectant", "emollient"],
    "keep skin healthy": ["gentle-cleansing", "soothing", "non-comedogenic"],
}


def _ings(p):
    return [i.lower() for i in p.get("key_ingredients", [])]


def _actives(p):
    ings = _ings(p)
    return {a for a, keys in ACTIVE_KEYS.items()
            if any(k in i for k in keys for i in ings)}


def _has_unwanted(p, unwanted):
    ings = _ings(p)
    for u in unwanted:
        subs = UNWANTED_ALIASES.get(u.lower(), [u.lower()])
        if any(s in i for s in subs for i in ings):
            return True
    return False


def _score(p, prof):
    skin_type = prof["skin_type"]
    concerns = prof["concerns"]
    goal = prof["goal"]
    age = prof["age"]
    reasons = []
    score = 0

    if skin_type in p.get("suitable_skin_types", []):
        score += 35
        reasons.append(f"Suits {skin_type} skin")

    if concerns:
        matched = [c for c in concerns if c in p.get("suitable_conditions", [])]
        if matched:
            score += round(45 * len(matched) / len(concerns))
            reasons.append("Targets " + ", ".join(matched))
    else:
        score += 20

    tags = p.get("functional_tags", [])
    # goal boleh lebih dari satu (senarai)
    hit = [g for g in goal if any(t in tags for t in GOAL_TAGS.get(g, []))]
    if hit:
        score += 15
        reasons.append("Supports your goal: " + ", ".join(hit))

    if age in ("30-39", "40+") and "anti-aging" in tags:
        score += 5
        reasons.append("Anti-ageing support for your age group")

    return min(score, 100), reasons


def _compact(p, score, reasons, caution, resolve_image_url):
    return {
        "id": p["id"],
        "name": p["name"],
        "brand": p.get("brand", ""),
        "category": p["category"],
        "price_myr": p.get("price_myr"),
        "image_url": resolve_image_url(p),
        "key_ingredients": p.get("key_ingredients", []),
        "score": score,
        "reasons": reasons,
        "caution": caution,
    }


def _goals(raw):
    """Terima satu goal (string) atau beberapa (senarai) -> senarai huruf kecil."""
    if not raw:
        return []
    if isinstance(raw, str):
        raw = [x for x in raw.split(",")]
    return [str(g).strip().lower() for g in raw if str(g).strip()]


def build_routine(products, profile, resolve_image_url=lambda p: None):
    prof = {
        "skin_type": (profile.get("skin_type") or "normal").lower(),
        "concerns": [c.lower() for c in profile.get("concerns", [])],
        "goal": _goals(profile.get("goal")),
        "age": profile.get("age") or "",
        "pregnant": bool(profile.get("pregnant")),
        "unwanted": [u.lower() for u in profile.get("unwanted", [])],
    }
    notes = []

    # ---- 1) filter ----
    pool = []
    for p in products:
        if _has_unwanted(p, prof["unwanted"]):
            continue
        acts = _actives(p)
        caution = None
        if prof["pregnant"]:
            if acts & PREGNANCY_EXCLUDE:
                continue
            if acts & PREGNANCY_CAUTION:
                caution = "Ask your doctor before using while pregnant or breastfeeding."
        pool.append((p, caution))

    if prof["pregnant"]:
        notes.append(
            "Pregnancy/breastfeeding mode is on: retinol/retinoid products are left out. "
            "Please confirm any active ingredient with your doctor."
        )
    if prof["unwanted"]:
        notes.append("Products with your unwanted ingredients are left out.")

    # ---- 2) score ----
    scored = []
    for p, caution in pool:
        s, r = _score(p, prof)
        if caution:
            s = max(s - 15, 0)
        scored.append((p, s, r, caution))
    scored.sort(key=lambda x: x[1], reverse=True)

    def candidates(categories, exclude_actives=False, exclude_retinol=False,
                   exclude_ids=(), min_score=30, need_concern=False):
        out = []
        for p, s, r, c in scored:
            if p["category"] not in categories or p["id"] in exclude_ids:
                continue
            if s < min_score:
                continue  # too weak a match, better to skip than recommend
            acts = _actives(p)
            if exclude_actives and acts:
                continue
            if exclude_retinol and "retinol" in acts:
                continue
            if need_concern and not (
                set(prof["concerns"]) & set(p.get("suitable_conditions", []))
            ):
                continue
            out.append((p, s, r, c))
        return out

    def make_step(step_id, title, cands, note=None, alts=3):
        if not cands:
            return None
        top = cands[0]
        step = {
            "id": step_id,
            "title": title,
            "note": note,
            "product": _compact(top[0], top[1], top[2], top[3], resolve_image_url),
            "alternatives": [
                _compact(p, s, r, c, resolve_image_url) for p, s, r, c in cands[1:1 + alts]
            ],
        }
        return step

    def active_note(p):
        a = _actives(p)
        if "retinol" in a:
            return ("Use 2-3 nights a week and build up slowly. Do not use on the same "
                    "night as AHA/BHA. Wear sunscreen the next morning.")
        if a:
            return "Start 2-3 times a week and moisturise after. Do not use on the same night as retinol."
        return None

    pores_like = bool(set(prof["concerns"]) & {"pores", "blackheads", "acne"})
    oily_like = prof["skin_type"] in ("oily", "combination")

    # ---- 3) morning ----
    am = []
    s = make_step("cleanser", "Cleanser", candidates({"cleanser"}))
    if s: am.append(s)
    if oily_like or pores_like:
        s = make_step("toner", "Toner", candidates({"toner"}, min_score=50, need_concern=True))
        if s: am.append(s)
    s = make_step("serum", "Serum", candidates({"serum"}, exclude_retinol=True))
    if s: am.append(s)
    s = make_step("moist", "Moisturiser", candidates({"moisturizer"}, exclude_retinol=True))
    if s: am.append(s)
    s = make_step("spf", "Sunscreen", candidates({"sunscreen"}),
                  note="Reapply every 2 hours when outdoors.")
    if s: am.append(s)

    # ---- 4) evening (only one active-type product per night) ----
    pm = []
    treat_c = candidates({"treatment"}, min_score=40, need_concern=True)
    if not treat_c and prof["concerns"]:
        # elak malam tanpa treatment: ambil treatment yang sasar concern walau
        # skin type tak sepadan sepenuhnya
        treat_c = candidates({"treatment"}, min_score=0, need_concern=True)
    if not treat_c:
        # tiada concern dalam profile (atau tiada padanan): ambil treatment
        # terbaik ikut skin type / goal supaya reminder treatment tetap ada
        treat_c = candidates({"treatment"}, min_score=0)
    treat_step = make_step(
        "treatment", "Treatment", treat_c,
        note=active_note(treat_c[0][0]) if treat_c else None)
    night_has_active = bool(treat_c and _actives(treat_c[0][0]))

    s = make_step("cleanser", "Cleanser",
                  candidates({"cleanser"}, exclude_actives=night_has_active))
    if s: pm.append(s)
    if treat_step:
        pm.append(treat_step)
    else:
        s = make_step("serum", "Serum", candidates({"serum"}, exclude_retinol=True))
        if s: pm.append(s)
    s = make_step("moist", "Moisturiser",
                  candidates({"moisturizer"}, exclude_actives=night_has_active))
    if s: pm.append(s)

    notes.append("Introduce one new active at a time and patch test first.")
    notes.append("This is a rule-based match for cosmetic skincare, not medical advice.")

    return {"am": am, "pm": pm, "notes": notes, "profile": prof}