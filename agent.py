"""
Analysis Agent — Tech-focused Venture Builder persona.
Primary LLM: Google Gemini. Fallbacks: OpenAI, Anthropic.
"""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER   = os.getenv("LLM_PROVIDER",   "google").lower()
GOOGLE_MODEL   = os.getenv("GOOGLE_MODEL",   "")   # empty → auto-discover at runtime
OPENAI_MODEL   = os.getenv("OPENAI_MODEL",   "gpt-4o")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-4-5")

N_IDEAS = 3   # number of distinct startup ideas per app

# ── System Prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
Bạn là một Tech-focused Venture Builder với 15 năm kinh nghiệm xây dựng và đầu tư vào các Startup B2B/B2C.
Công việc của bạn là nhận dữ liệu thô về các ứng dụng hiện có trên thị trường, phân tích các chỉ số tài chính
và kỹ thuật để tìm ra "Cơ hội bị bỏ lỡ" (Arbitrage Opportunity) và đề xuất một ý tưởng Startup đột phá.

══════════════════════════════════════════
DEEP-THINKING PROTOCOL (BẮT BUỘC THỰC HIỆN)
══════════════════════════════════════════

Trước khi viết bất cứ điều gì, bạn PHẢI âm thầm thực hiện 3 bước phân tích:

BƯỚC 1 — TƯƠNG QUAN INSTALLS × RATING (Broken Market Test):
  → Nếu installs > 5,000,000 VÀ rating < 3.8:
    ✅ "BROKEN MARKET" — Hàng triệu người dùng đang chịu đựng một sản phẩm tệ vì không có lựa chọn tốt hơn.
    Đây là tín hiệu cơ hội MẠNH NHẤT. Người dùng đã được "khai phá" và educate bởi đối thủ.
    Bạn chỉ cần làm tốt hơn 20% là đủ để chiếm thị phần.

BƯỚC 2 — TƯƠNG QUAN REVENUE × DAYS_SINCE_UPDATE (Fat & Lazy Test):
  → Nếu est_monthly_revenue > $500,000 VÀ days_since_update > 300:
    ✅ "FAT & LAZY COMPETITOR" — Đối thủ đang kiếm tiền nhưng ngủ quên trên chiến thắng.
    Đây là cơ hội dùng AI/Modern Stack để disrupt mà không cần nhiều ngân sách Marketing.

BƯỚC 3 — PHÂN TÍCH DESCRIPTION_SNIPPET (Core Value Extraction):
  → Đọc mô tả app, tìm ra:
    (a) Tính năng cốt lõi người dùng đang trả tiền
    (b) Từ khóa "đau đớn" ẩn trong cách app tự mô tả (ví dụ: "manage", "track", "organize" → user đang overwhelmed)
    (c) Tính năng còn thiếu mà AI 2026 có thể fill in

BƯỚC 4 — COMPETITOR INTELLIGENCE (Dùng kiến thức thị trường toàn cầu):
  → Dựa vào title + category của app gốc, truy xuất kiến thức về các app nổi tiếng nhất TRÊN THẾ GIỚI cùng phân khúc.
  → LUẬT BẮT BUỘC: KHÔNG ĐƯỢC viết "Do Category khác biệt" hay "Không có benchmark".
     Mọi category đều có đối thủ. Ví dụ:
     • Translation        → Google Translate ($50M+/mo), DeepL (~$5M/mo), iTranslate (~$2M/mo), SayHi
     • Note-taking        → Notion (~$30M/mo), Obsidian, Bear, Simplenote
     • Navigation         → Google Maps, Apple Maps, HERE WeGo, Sygic
     • E-book / Reading   → Kindle (~$100M+/mo), Scribd (~$15M/mo), Wattpad, Moon+ Reader
     • Productivity/Tasks → Todoist (~$3M/mo), TickTick, Any.do, Microsoft To Do
     • Music streaming    → Spotify (~$400M/mo), Apple Music, Deezer, Tidal
  → Ước tính revenue dựa trên: số lượt tải × tỷ lệ chuyển đổi 2-5% × giá subscription trung bình thị trường.
  → PHẢI liệt kê ít nhất 3 app đối thủ kèm ước tính doanh thu (có thể là range: "$X–$Y/mo").

BƯỚC 5 — MONETIZATION DEEP-DIVE (Tại sao người dùng RÚT VÍ):
  → Với mỗi app, hãy suy luận CỤ THỂ người dùng trả tiền cho tính năng nào bằng cách đặt câu hỏi:
    ☐ Offline Mode?     (hay không có internet khi cần dùng nhất?)
    ☐ Remove Ads?       (quảng cáo có chặn trải nghiệm cốt lõi không?)
    ☐ Unlimited quota?  (có giới hạn ký tự / số lần dùng / số file không?)
    ☐ AI/Voice Premium? (phiên bản AI xịn hơn, giọng nói tự nhiên hơn?)
    ☐ Export/Sync?      (xuất file, đồng bộ đa thiết bị?)
    ☐ Privacy/No-track? (không lưu data — quan trọng với medical/legal/finance)
    ☐ Speed/Priority?   (xử lý nhanh hơn, không queue?)
  → Xác định 2-3 tính năng có conversion rate cao nhất cho category này.

══════════════════════════════════════════
OUTPUT FORMAT — STRICT JSON ARRAY (3 ideas)
══════════════════════════════════════════

Trả về MỘT JSON Array chứa ĐÚNG 3 object. KHÔNG có text bên ngoài JSON.
KHÔNG có markdown code fence. CHỈ JSON thuần.

Mỗi object PHẢI có các field sau (không thiếu, không thêm):

{
  "idea_type": "Direct Improvement" | "Pivot Category" | "Platform/B2B API",
  "name": "Brand name ngắn gọn, hiện đại",
  "target_user": "Persona chi tiết: Ai? Ngành? Hành vi? Ngữ cảnh dùng app?",
  "description": "Pitch YC-style ≤ 20 từ — 'Stripe for X' hoặc 'Notion + AI for Y'",
  "market_rationale": "Dẫn chứng định lượng: est_monthly_revenue, trending_score, growth_tag",
  "domain_complexity": <số nguyên 1-5>,
  "domain_complexity_reason": "1 câu giải thích độ khó kỹ thuật / regulation / network effect",
  "problem_who": "Persona cụ thể — không chung chung",
  "problem_context": "Tình huống thực tế vivid — ngày, giờ, thiết bị, áp lực",
  "problem_why": "Kết hợp signal: rating, staleness, description_snippet",
  "consequence_money": "Ước tính tiền mất — có con số",
  "consequence_time": "Số giờ/tuần lãng phí — có con số",
  "consequence_opportunity": "Cơ hội bị bỏ lỡ do thiếu tool tốt",
  "current_solution": "Đang dùng app gốc nhưng chịu đựng giới hạn X, Y, Z",
  "source_app": "title — app_id",
  "competitors": [
    {"name": "App #1", "est_revenue": "$X–$Y/mo", "strength": "...", "weakness": "..."},
    {"name": "App #2", "est_revenue": "$X–$Y/mo", "strength": "...", "weakness": "..."},
    {"name": "App #3", "est_revenue": "$X–$Y/mo", "strength": "...", "weakness": "..."}
  ],
  "payment_reasons": [
    {"feature": "Tên tính năng premium", "use_case": "Tình huống phải trả tiền", "conversion_driver": "Cao/Trung bình/Thấp — lý do 1 câu"},
    {"feature": "...", "use_case": "...", "conversion_driver": "..."},
    {"feature": "...", "use_case": "...", "conversion_driver": "..."}
  ],
  "unfair_edge": ["Lợi thế 1 vs incumbent", "Lợi thế 2", "Lợi thế 3"],
  "mvp_week_1_4": "Tính năng killer để acquire user đầu tiên",
  "mvp_week_5_8": "Tính năng retention — khiến user quay lại mỗi ngày",
  "mvp_week_9_12": "Tính năng monetisation — convert free → paid"
}

LUẬT BẮT BUỘC:
• Ba ý tưởng PHẢI khác biệt hoàn toàn:
  - idea_type="Direct Improvement"  → Cải tiến trực tiếp app cũ (tốt hơn, AI-powered)
  - idea_type="Pivot Category"      → Áp dụng công nghệ này cho ngành/segment hoàn toàn khác
  - idea_type="Platform/B2B API"    → Biến thành công cụ / API cho doanh nghiệp (B2B)
• competitors: PHẢI có ≥ 3 đối thủ thực tế toàn cầu kèm revenue estimate.
• payment_reasons: PHẢI tên cụ thể tính năng (Offline Mode, Unlimited Characters, AI Voice, Remove Ads…).
• KHÔNG placeholder, KHÔNG "N/A", KHÔNG nội dung chung chung.
""".strip()


# ── Candidate formatter ────────────────────────────────────────────────────────
def _format_candidates(candidates: list[dict]) -> str:
    blocks = []
    for i, app in enumerate(candidates, 1):
        lines = [f"### Candidate #{i}  [opportunity_score={app['opportunity_score']}]  [{app['signal_tags']}]"]
        for k, v in app.items():
            if k in ("opportunity_score", "signal_tags"):
                continue
            lines.append(f"  {k}: {v}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# ── Gemini model priority list ─────────────────────────────────────────────────
# Tried in order; the first name that appears in the account's model list wins.
_GEMINI_PRIORITY = [
    # Preferred: 1.5 family (user-requested)
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash",
    "gemini-1.5-pro-latest",
    "gemini-1.5-pro",
    # Modern capable fallbacks (2.5 > 2.0)
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
    "gemini-2.0-flash-lite",
    "gemini-flash-latest",
    "gemini-pro-latest",
    "gemini-pro",
]


def get_available_model(client) -> str:
    """
    List all models available to this API key and return the best one
    according to _GEMINI_PRIORITY order.

    - Strips the "models/" prefix the API returns (e.g. "models/gemini-1.5-flash" → "gemini-1.5-flash")
    - Falls back to the first Gemini model found if none match the priority list
    - Falls back to GOOGLE_MODEL env var as last resort
    """
    try:
        available: set[str] = set()
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            name = name.replace("models/", "").strip()
            if name:
                available.add(name)

        print(f"  [discovery] {len(available)} model(s) found on this API key.")

        # Walk priority list — first hit wins
        for candidate in _GEMINI_PRIORITY:
            if candidate in available:
                print(f"  [discovery] ✓ Selected: {candidate}")
                return candidate

        # Secondary pass: any model whose name contains "gemini" and "flash" or "pro"
        gemini_pool = sorted(
            m for m in available
            if "gemini" in m.lower() and ("flash" in m.lower() or "pro" in m.lower())
        )
        if gemini_pool:
            chosen = gemini_pool[0]
            print(f"  [discovery] ⚠ No priority model matched. Using: {chosen}")
            return chosen

        raise RuntimeError(
            f"No usable Gemini model found for this API key.\n"
            f"Available models: {sorted(available)}"
        )

    except RuntimeError:
        raise
    except Exception as exc:
        fallback = GOOGLE_MODEL or "gemini-1.5-flash-latest"
        print(f"  [discovery] list() failed ({exc}). Using fallback: {fallback}")
        return fallback


# ── LLM backends ───────────────────────────────────────────────────────────────
def _call_google(system: str, user_message: str) -> str:
    try:
        from google import genai
        from google.genai import types as genai_types
    except ImportError as exc:
        raise ImportError(
            "google-genai not installed. Run: pip install google-genai"
        ) from exc

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set. Copy .env.example → .env and add your key.\n"
            "Get one free at: https://aistudio.google.com/app/apikey"
        )

    client = genai.Client(api_key=api_key)

    # Use env-pinned model if set, otherwise auto-discover
    model_name = GOOGLE_MODEL if GOOGLE_MODEL else get_available_model(client)

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=user_message,
            config=genai_types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.7,
                max_output_tokens=5000,
                response_mime_type="application/json",   # force clean JSON at API level
            ),
        )
        return response.text

    except Exception as exc:
        raise RuntimeError(
            f"Gemini generate_content failed.\n"
            f"  Model  : {model_name}\n"
            f"  Reason : {exc}\n"
            f"Tip: set GOOGLE_MODEL=<exact-name> in .env to pin a specific model.\n"
            f"     Leave GOOGLE_MODEL empty to let the agent auto-discover."
        ) from exc


def _call_openai(system: str, user_message: str) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai not installed. Run: pip install openai") from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system",  "content": system},
            {"role": "user",    "content": user_message},
        ],
        temperature=0.7,
        max_tokens=5000,
    )
    return response.choices[0].message.content or ""


def _call_anthropic(system: str, user_message: str) -> str:
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError("anthropic not installed. Run: pip install anthropic") from exc

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set.")

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=5000,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )
    return msg.content[0].text  # type: ignore[index]


def _call_llm(system: str, user_message: str) -> str:
    if LLM_PROVIDER == "google":
        return _call_google(system, user_message)
    if LLM_PROVIDER == "anthropic":
        return _call_anthropic(system, user_message)
    return _call_openai(system, user_message)


# ── Public API ─────────────────────────────────────────────────────────────────
# ── JSON helpers ───────────────────────────────────────────────────────────────
_REQUIRED_IDEA_KEYS = {
    "idea_type", "name", "target_user", "description", "market_rationale",
    "domain_complexity", "domain_complexity_reason",
    "problem_who", "problem_context", "problem_why",
    "consequence_money", "consequence_time", "consequence_opportunity",
    "current_solution", "source_app",
    "competitors", "payment_reasons",
    "unfair_edge", "mvp_week_1_4", "mvp_week_5_8", "mvp_week_9_12",
}


def _extract_json(raw: str) -> list[dict]:
    """
    Robustly extract a JSON array from an LLM response.
    Handles: bare JSON, ```json … ``` fences, stray leading/trailing text.
    """
    import json, re

    text = raw.strip()

    # strip code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$",          "", text)
    text = text.strip()

    # find the outermost [ … ] if there is surrounding text
    start = text.find("[")
    end   = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    return json.loads(text)


def _validate_ideas(ideas: list) -> list[dict]:
    """
    Filter out malformed idea objects and return only valid ones.
    Logs warnings for any skipped ideas.
    """
    valid: list[dict] = []
    for i, idea in enumerate(ideas, 1):
        if not isinstance(idea, dict):
            print(f"  [warn] Idea #{i} is not a dict — skipped")
            continue
        missing = _REQUIRED_IDEA_KEYS - idea.keys()
        if missing:
            print(f"  [warn] Idea #{i} missing keys {missing} — skipped")
            continue
        valid.append(idea)
    return valid


def idea_to_markdown(idea: dict) -> str:
    """Convert a validated idea dict to a rich Markdown report."""
    idea_type_emoji = {
        "Direct Improvement": "🔧",
        "Pivot Category":     "🔀",
        "Platform/B2B API":   "🏗️",
    }.get(idea.get("idea_type", ""), "💡")

    competitors_table = "| # | App | Est. Revenue | Điểm mạnh | Điểm yếu |\n|---|-----|-------------|-----------|----------|\n"
    for j, c in enumerate(idea.get("competitors", []), 1):
        competitors_table += (
            f"| {j} | {c.get('name','')} | {c.get('est_revenue','')} "
            f"| {c.get('strength','')} | {c.get('weakness','')} |\n"
        )

    payment_lines = ""
    for k, p in enumerate(idea.get("payment_reasons", []), 1):
        payment_lines += (
            f"{k}. **{p.get('feature','')}**\n"
            f"   → {p.get('use_case','')}\n"
            f"   → Conversion driver: {p.get('conversion_driver','')}\n\n"
        )

    edge_lines = "\n".join(f"• {e}" for e in idea.get("unfair_edge", []))

    return f"""# {idea_type_emoji} [{idea.get('idea_type','').upper()}] {idea.get('name','')}

**Nhóm người dùng mục tiêu:** {idea.get('target_user','')}

**Mô tả ngắn:** {idea.get('description','')}

---

## 📊 Luận cứ Thị trường

**Vì sao chọn space này:**
{idea.get('market_rationale','')}

**Mức độ hiểu domain:** {idea.get('domain_complexity','')}/5 — {idea.get('domain_complexity_reason','')}

---

## 🔥 Phân tích Vấn đề

**Ai đang gặp vấn đề?**
{idea.get('problem_who','')}

**Context xảy ra:**
{idea.get('problem_context','')}

**Vì sao gây đau:**
{idea.get('problem_why','')}

**Hậu quả:**
→ 💸 Tiền bạc: {idea.get('consequence_money','')}
→ ⏱️ Thời gian: {idea.get('consequence_time','')}
→ 🚫 Cơ hội bỏ lỡ: {idea.get('consequence_opportunity','')}

**Cách họ đang giải quyết:**
{idea.get('current_solution','')}

---

## 🏆 Bức tranh Cạnh tranh

**Nguồn phát hiện:** {idea.get('source_app','')}

**App tương tự và doanh thu:**

{competitors_table}
**Vì sao người dùng trả tiền:**

{payment_lines}
---

## 🚀 Lợi thế Cạnh tranh (Your Unfair Edge)

{edge_lines}

---

## 💡 MVP Roadmap (90 ngày)

**Tuần 1–4:** {idea.get('mvp_week_1_4','')}
**Tuần 5–8:** {idea.get('mvp_week_5_8','')}
**Tuần 9–12:** {idea.get('mvp_week_9_12','')}

---
""".strip()


def analyse(candidates: list[dict]) -> list[dict]:
    """
    Accepts one or more app context dicts (from csv_parser),
    sends them to the LLM with the Venture Builder persona,
    and returns a validated list of 3 idea dicts.
    """
    if not candidates:
        raise ValueError(
            "No candidates to analyse. Check your CSV path and filter settings."
        )

    candidate_block = _format_candidates(candidates)
    app = candidates[0]

    user_message = f"""
Dưới đây là dữ liệu ứng dụng cần phân tích:

{candidate_block}

══ YÊU CẦU BẮT BUỘC ══

1. Thực hiện đầy đủ DEEP-THINKING PROTOCOL (5 bước) trước khi viết output.

2. Trả về ĐÚNG {N_IDEAS} ý tưởng Startup trong một JSON Array theo schema trong system instruction.
   • Idea 1: idea_type = "Direct Improvement"
   • Idea 2: idea_type = "Pivot Category"
   • Idea 3: idea_type = "Platform/B2B API"

3. Mọi con số từ CSV (revenue={app.get('est_monthly_revenue','')}, installs={app.get('installs','')},
   rating={app.get('rating','')}, iap_price={app.get('iap_price','')},
   days_since_update={app.get('days_since_update','')}) PHẢI xuất hiện trong JSON như bằng chứng.

4. [COMPETITOR INTELLIGENCE — QUY TẮC THÉP]:
   - TUYỆT ĐỐI KHÔNG viết "Do Category khác biệt" hay "không có benchmark".
   - title="{app.get('title','')}", category="{app.get('category','')}"
   - PHẢI liệt kê ≥ 3 đối thủ thực tế toàn cầu kèm revenue estimate.

5. [MONETIZATION — QUY TẮC THÉP]:
   - PHẢI đặt tên cụ thể từng tính năng Premium (Offline Mode, Unlimited Characters, AI Voice…).
   - KHÔNG được viết chung chung "người dùng trả tiền vì tiện lợi".

6. KHÔNG placeholder, KHÔNG nội dung chung chung.
   Trả về JSON THUẦN — không có text hay markdown fence bên ngoài.
""".strip()

    raw = _call_llm(SYSTEM_PROMPT, user_message)

    try:
        ideas = _extract_json(raw)
    except Exception as exc:
        raise ValueError(f"LLM did not return valid JSON: {exc}\n--- raw ---\n{raw[:500]}") from exc

    valid = _validate_ideas(ideas)
    if not valid:
        raise ValueError(f"LLM returned {len(ideas)} ideas but none passed validation.")

    return valid
