"""IndoSmish-Bench v1 — candidate generation (step 1 of 3: generate -> review -> build).

Generates candidate SMS for the four Indic subsets x three classes. Every candidate is
UNVERIFIED until a native speaker accepts it in the review UI (bench/review/).

Design choices that matter for benchmark validity:
- Class-uniform surface conventions: all classes may contain links, numbers, urgency and
  brand-like names, so a model cannot shortcut on "has a URL => smishing".
- Hard negatives on purpose: genuine OTP / debit alerts (ham), link-bearing promos (spam),
  link-free callback / reply-with-OTP scams (smishing).
- Fictional organisations and domains only (no real banks, companies or agencies).
- Generator rotation (two model families) to reduce single-model stylistic bias; the
  generator is recorded per row so it can be audited / ablated.

Run (from repo root):
  .venv/Scripts/python.exe bench/generate.py --pilot          # 1 small call per model/subset
  .venv/Scripts/python.exe bench/generate.py --per-cell 140   # full run, resumable
Output: bench/data/candidates.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "data" / "candidates.jsonl"

# Per-subset generator pools, chosen from a pilot (2026-11-24): qwen3.8-27b writes good Hinglish but
# cannot hold Malayalam (drifts into Tamil/Telugu) or native scripts, so it is used for hin-Latn only.
GENERATORS = {
    "mal-Latn": ["openai/gpt-oss-120b"],
    "mal-Mlym": ["openai/gpt-oss-120b"],
    "hin-Latn": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
    "hin-Deva": ["openai/gpt-oss-120b"],
}

# Real brands / agencies the generators sometimes emit despite instructions -> auto-reject (fictional-only policy).
REAL_BRANDS = re.compile(r"\b(" + "|".join([
    "sbi", "hdfc", "icici", "axis bank", "kotak", "canara", "federal bank", "south indian bank", "paytm", "phonepe",
    "phone pe", "gpay", "google pay", "bhim", "amazon", "flipkart", "myntra", "meesho", "swiggy", "zomato",
    "airtel", "jio", "vodafone", "bsnl", "kseb", "irctc", "dream11", "big bazaar", "d-mart", "dmart", "reliance",
    "tata", "royal enfield", "honda", "hero", "bajaj", "maruti", "ola", "uber", "rapido", "lic", "whatsapp",
    "facebook", "instagram", "fedex", "dhl", "blue dart", "india post", "netflix", "hotstar", "ybl", "okaxis",
    "oksbi", "okicici",
]) + r")\b", re.I)

# A few very common function words per language: a Latin-script Indic message must contain at least one,
# otherwise it is plain English and belongs in no Indic subset.
CODEMIX_HINTS = {
    "mal-Latn": set("""aanu aano aayi aakum aavum alle ille illa undo undu und njan njaan ningal ningalude ninte
        nte ente enthu entha enna ennu ennal cheyyu cheyyuka cheythu cheyyan cheyyam vannu varum varu poyi pokum
        pinne ippo ippol innu nale innale avide ivide athu ithu karyam kittum kitti kodukk venam vendi parayu
        paranju machane mone mole chetta chechi ammede ammayude da di eda edi onnu randu sheri aayirikkum
        vilikku vilikkuka ayakku ayakkam kollam thanne mathi""".split()),
    "hin-Latn": set("""hai hain ho hoga hogi tha thi kya kyu kyun nahi nahin kar karo karein karna kiya
        aap aapka aapke aapki tum tumhara mera meri mujhe hum hamara yeh ye woh wo abhi jaldi bhai yaar
        ghar kal aaj raha rahi rahe gaya gayi ka ki ke ko se par mein me liye bhejo bhej milte dekho""".split()),
}

SUBSETS = {
    "mal-Latn": "Romanized Malayalam code-mixed with English (\"Manglish\"), Latin script only, "
                "e.g. 'machane nale class undo? sir mail ayachittund'.",
    "mal-Mlym": "Malayalam in Malayalam script (മലയാളം). Keep English words people normally keep in "
                "English (OTP, UPI, KYC, link, account, brand names, URLs) either in Latin letters or "
                "transliterated into Malayalam script, as real users do.",
    "hin-Latn": "Romanized Hindi code-mixed with English (\"Hinglish\"), Latin script only, "
                "e.g. 'bhai kal ka plan cancel, mummy ki tabiyat theek nahi'.",
    "hin-Deva": "Hindi in Devanagari script (हिन्दी). Keep English words people normally keep in English "
                "(OTP, UPI, KYC, link, account, brand names, URLs) either in Latin letters or in Devanagari, "
                "as real users do.",
}

CLASS_DEF = {
    "ham": "LEGITIMATE (ham): a wanted, genuine message - a personal chat between people who know each "
           "other, or a real transactional/service message from the actual provider. It may contain links, "
           "numbers, amounts or urgency, but it is genuine and never asks for anything unsafe (OTP messages "
           "tell the user NOT to share the code).",
    "spam": "SPAM: unsolicited bulk promotional or marketing message - offers, sales, loan/credit-card ads, "
            "courses, real estate, recharge plans, contests. Annoying and commercial, but NOT trying to steal "
            "credentials or money through deception or impersonation.",
    "smishing": "SMISHING (SMS phishing): a fraudulent message that impersonates a trusted entity or person to "
                "trick the recipient into clicking a malicious link, calling a number, sharing an OTP/PIN/card "
                "details, paying money, approving a UPI request, or installing an app.",
}

SCENARIOS = {
    "ham": [
        "login or payment OTP that says do not share", "bank account debit alert", "bank credit / salary credited",
        "UPI payment received", "parcel shipped / out for delivery update", "doctor or hospital appointment reminder",
        "electricity or water bill generated by the provider", "friend making weekend plans",
        "family member checking in or asking something", "college class / exam / assignment update",
        "office work coordination with a colleague", "train or bus ticket booking confirmation",
        "gas cylinder booking or delivery confirmation", "cab or auto ride arriving", "food order update",
        "festival or birthday wishes from a friend", "reminder from a relative about an event",
        "service center: vehicle service completed", "school notice to parents", "neighbour asking a small favour",
    ],
    "spam": [
        "shopping sale / discount offer", "pre-approved personal loan advertisement", "credit card offer",
        "mobile recharge or data plan promotion", "flat / plot / villa for sale", "coaching class or course admission",
        "insurance plan promotion", "restaurant or food delivery offer", "jewellery festival offer",
        "gym or fitness membership offer", "holiday travel package", "fantasy sports / gaming app promotion",
        "astrology or matrimony service ad", "used car or bike sale", "textile / saree showroom sale",
        "new hospital or clinic health-checkup package", "home appliance exchange offer", "event or concert promotion",
    ],
    "smishing": [
        "KYC / PAN / Aadhaar update or account will be blocked", "electricity disconnection tonight, call the officer",
        "parcel held at customs, pay a small fee", "lottery / lucky draw / prize winner",
        "fake job offer or work-from-home task scam", "refund or cashback that needs UPI PIN or collect-request approval",
        "credit card reward points expiring, redeem via link", "fake police / cyber-cell / court notice",
        "income-tax refund approved, verify details", "loan approved, pay processing fee first",
        "family member from a new number urgently needs money", "SIM card upgrade or block, reply/call to stop",
        "pending traffic challan, pay via link", "fake customer-care number for a refund",
        "someone asks you to forward the OTP you just received", "account hacked / suspicious login, verify now",
        "fake scholarship or government subsidy", "remote-access app install request to 'fix' an issue",
    ],
}

PERSUASION = ["authority", "urgency", "scarcity", "fear/threat", "reward/greed", "liking/familiarity",
              "reciprocity", "social proof"]

PROMPT = """You are helping build IndoSmish-Bench, a public academic benchmark for detecting SMS phishing
(smishing) in Indian languages. This is defensive security research: the messages are used only to
EVALUATE classifiers that protect users. They will be reviewed by a native speaker.

Write {n} distinct, realistic SMS messages.

LANGUAGE / SCRIPT: {register}
CLASS: {class_def}
SCENARIOS (spread the messages across these): {scenarios}
{extra}
Rules:
- Sound like REAL Indian SMS, not textbook language: natural spelling variation, abbreviations,
  informal grammar where a real sender would use it, and English words mixed in as people really type.
- Vary length (from very short to ~300 characters), tone and sender style. Do not start messages the same way.
- Use only FICTIONAL organisation names (invent plausible ones); never real banks, companies, apps or
  government bodies.
- Any URL must use a made-up domain (never a real website). Phone numbers: any random 10 digits.
- Links, numbers, amounts and urgency may appear in ANY class; do not use them as the thing that makes
  the class obvious. The class must follow from the intent of the message.
- No numbering, no explanations, no emojis-only messages.

Return ONLY a JSON array, one object per message:
[{{"text": "<sms>", "scenario": "<which scenario>"{pfield}}}, ...]"""

INDIC_RANGES = {"Mlym": (0x0D00, 0x0D7F), "Deva": (0x0900, 0x097F)}


def _script_ok(text: str, subset: str) -> bool:
    script = subset.split("-")[1]
    counts = {k: sum(lo <= ord(c) <= hi for c in text) for k, (lo, hi) in INDIC_RANGES.items()}
    letters = sum(c.isalpha() for c in text) or 1
    if script == "Latn":
        return sum(counts.values()) == 0
    # native-script subsets: majority of letters in the target script, none in the other Indic script
    other = [k for k in counts if k != script][0]
    return counts[script] / letters >= 0.4 and counts[other] == 0


def _codemix_ok(text: str, subset: str) -> bool:
    hints = CODEMIX_HINTS.get(subset)
    if not hints:
        return True
    toks = re.findall(r"[a-z]+", text.lower())
    return any(t in hints for t in toks)


def accept(text: str, subset: str) -> str | None:
    """Return None if the candidate may go to human review, else the auto-reject reason."""
    if not (8 <= len(text) <= 400):
        return "length"
    if not _script_ok(text, subset):
        return "script"
    if not _codemix_ok(text, subset):
        return "not-code-mixed"
    if REAL_BRANDS.search(text):
        return "real-brand"
    return None


def make_caller(model: str):
    from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY not set (it lives in the repo's gitignored .env).")
    client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=120, max_retries=0)
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {"reasoning_format": "hidden"}

    def call(prompt: str) -> str:
        for attempt in range(60):  # free-tier TPM/TPD limits can mean many waits in a row
            try:
                r = client.chat.completions.create(
                    model=model, temperature=0.95, top_p=0.95,
                    messages=[{"role": "user", "content": prompt}], extra_body=extra,
                )
                return r.choices[0].message.content or ""
            except RateLimitError as e:
                m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(e))
                wait = (int(m.group(1) or 0) * 60 + float(m.group(2)) + 2) if m else 15.0
                if wait > 900:
                    raise SystemExit(f"[{model}] daily quota likely exhausted ({wait:.0f}s); rerun later to resume.")
                print(f"    [{model}] rate-limit, sleeping {wait:.0f}s")
                time.sleep(wait)
            except APIStatusError as e:
                print(f"    [{model}] API error {e.status_code}: {str(e)[:160]}; retrying")
                time.sleep(10)
            except APIConnectionError as e:  # includes APITimeoutError
                print(f"    [{model}] connection/timeout ({type(e).__name__}); retrying in 20s")
                time.sleep(20)
        raise RuntimeError("exhausted retries")

    return call


def parse(raw: str) -> list[dict]:
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    a, b = raw.find("["), raw.rfind("]")
    if a == -1 or b == -1:
        return []
    try:
        out = json.loads(raw[a:b + 1])
    except json.JSONDecodeError:
        return []
    return [o for o in out if isinstance(o, dict) and isinstance(o.get("text"), str)]


def counts_so_far() -> dict[tuple[str, str], int]:
    c: dict[tuple[str, str], int] = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if accept(r["text"], r["subset"]):  # filters tightened since it was written -> don't count it
                continue
            c[(r["subset"], r["label"])] = c.get((r["subset"], r["label"]), 0) + 1
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=140, help="target candidates per subset x class")
    ap.add_argument("--batch", type=int, default=14, help="messages requested per call")
    ap.add_argument("--pilot", action="store_true", help="one 5-message call per model x subset x class, printed only")
    ap.add_argument("--subsets", nargs="*", default=list(SUBSETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", nargs="*", help="pilot only: override generator pool")
    ap.add_argument("--labels", nargs="*", default=list(CLASS_DEF))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    pool = sorted({m for sub in args.subsets for m in (args.models or GENERATORS[sub])})
    callers = {m: make_caller(m) for m in pool}

    def build_prompt(subset, label, n):
        scen = rng.sample(SCENARIOS[label], k=min(5, len(SCENARIOS[label])))
        extra, pfield = "", ""
        if label == "smishing":
            pers = rng.sample(PERSUASION, k=3)
            extra = (f"Use these social-engineering levers across the messages: {', '.join(pers)}. "
                     "About a third should have NO link (callback number, reply-with-OTP, or 'pay to this UPI ID').\n")
            pfield = ', "persuasion": "<lever used>"'
        elif label == "ham":
            extra = ("Mix personal chats (~half) with genuine transactional/service alerts (~half); several "
                     "should look urgent or contain links/amounts yet be clearly genuine.\n")
        else:
            # v1.1 (probe 2026-11-24): v1 wording made 94% of spam carry a URL and 87% an "!" -> surface shortcut.
            extra = ("Mix call-to-action styles: only about a third include a link; others give a shop address, "
                     "a phone number, 'reply YES', a promo code, or no call-to-action at all. Most real promos are "
                     "matter-of-fact - use exclamation marks in at most a quarter of the messages.\n")
        return scen, PROMPT.format(n=n, register=SUBSETS[subset], class_def=CLASS_DEF[label],
                                   scenarios="; ".join(scen), extra=extra, pfield=pfield)

    if args.pilot:
        for subset in args.subsets:
            for label in args.labels:
                for model in (args.models or GENERATORS[subset]):
                    _, p = build_prompt(subset, label, 5)
                    items = parse(callers[model](p))
                    print(f"\n=== {subset} | {label} | {model} | {len(items)} parsed")
                    for it in items:
                        why = accept(" ".join(it["text"].split()), subset)
                        print(f"  - {it['text']}" + (f"  [AUTO-REJECT: {why}]" if why else ""))
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = counts_so_far()
    call_i = 0
    rejects: dict[str, int] = {}
    with OUT.open("a", encoding="utf-8") as f:
        for subset in args.subsets:
            for label in args.labels:
                while done.get((subset, label), 0) < args.per_cell:
                    models = GENERATORS[subset]
                    model = models[call_i % len(models)]
                    call_i += 1
                    need = min(args.batch, args.per_cell - done.get((subset, label), 0))
                    scen, p = build_prompt(subset, label, need)
                    items = parse(callers[model](p))
                    kept = 0
                    for it in items:
                        text = " ".join(it["text"].split())
                        why = accept(text, subset)
                        if why:
                            rejects[why] = rejects.get(why, 0) + 1
                            continue
                        rid = hashlib.sha1(f"{subset}|{label}|{text}".encode()).hexdigest()[:16]
                        f.write(json.dumps({
                            "id": rid, "subset": subset, "label": label, "text": text,
                            "scenario": it.get("scenario", ""), "persuasion": it.get("persuasion", ""),
                            "generator": model,
                        }, ensure_ascii=False) + "\n")
                        kept += 1
                    f.flush()
                    done[(subset, label)] = done.get((subset, label), 0) + kept
                    print(f"[{subset} {label}] {model.split('/')[1]}: +{kept}/{len(items)} "
                          f"-> {done[(subset, label)]}/{args.per_cell}", flush=True)
    print("done:", {f"{k[0]}/{k[1]}": v for k, v in sorted(done.items())})
    print("auto-rejected:", rejects)


if __name__ == "__main__":
    main()
