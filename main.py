#!/usr/bin/env python3
"""
Analysis Agent — Venture Architect Pipeline
Reads CSV metadata, asks Gemini for 3 startup ideas per app in JSON mode,
then writes each idea to a separate markdown file.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import typer
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from rich.console import Console
from rich.panel import Panel

load_dotenv()

app = typer.Typer(add_completion=False, help="Generate startup idea reports from CSV metadata")
console = Console()

OUTPUT_ROOT = Path(__file__).parent / "output"
ERROR_LOG = Path(__file__).parent / "error.log"

CORE_COLUMNS = [
    "app_id",
    "title",
    "category",
    "estimated_revenue",
    "rating",
    "iap_price",
    "description_snippet",
    "last_updated",
    "installs",
]


def _sanitize(name: str) -> str:
    safe = re.sub(r"[^\w\s-]", "", str(name))
    safe = re.sub(r"[\s-]+", "_", safe).strip("_")
    return safe[:60] or "App"


def _clean_description(value: object) -> str:
    text = str(value or "")
    text = text.replace("\n", " ").replace("\r", " ")
    text = text.replace('"', "'")
    text = re.sub(r"[^\w\s\.,;:!?\-()/]", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:700]


def _log_error(app_name: str, message: str, raw: str = "") -> None:
    with ERROR_LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {app_name}: {message}\n")
        if raw:
            f.write(raw[:3000] + "\n")
        f.write("-" * 80 + "\n")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    if "est_monthly_revenue" in df.columns and "estimated_revenue" not in df.columns:
        df["estimated_revenue"] = df["est_monthly_revenue"]
    if "in_app_price" in df.columns and "iap_price" not in df.columns:
        df["iap_price"] = df["in_app_price"]
    if "id" in df.columns and "app_id" not in df.columns:
        df["app_id"] = df["id"]
    return df


def _build_prompt(row: dict) -> str:
    app_id = row.get("app_id", "Không có dữ liệu")
    title = row.get("title", "Không có dữ liệu")
    category = row.get("category", "Không có dữ liệu")
    installs = row.get("installs", "Không có dữ liệu")
    rating = row.get("rating", "Không có dữ liệu")
    iap_price = row.get("iap_price", "Không có dữ liệu")
    estimated_revenue = row.get("estimated_revenue", "Không có dữ liệu")
    last_updated = row.get("last_updated", "Không có dữ liệu")
    description_snippet = row.get("description_snippet", "Không có dữ liệu")

    return f"""
Bạn là Senior Startup Anthropologist & Venture Architect tại Việt Nam.
Nhiệm vụ: tạo 3 Startup Idea khác nhau, dựa trên dữ liệu app bên dưới, dưới dạng MARKDOWN TUYỆT ĐỐI (KHÔNG JSON).

QUY TẮC NGÔN NGỮ (BẮT BUỘC):
- Toàn bộ nội dung phải là Tiếng Việt có dấu.
- Văn phong phản biện, sắc bén, thực tế, tập trung vào dòng tiền và nỗi đau.

QUY TẮC OUTPUT (BẮT BUỘC, KHÔNG VI PHẠM):
- Trả về CHÍNH XÁC 3 báo cáo liên tiếp.
- Mỗi báo cáo bắt đầu bằng một marker duy nhất:
  <<<IDEA_1>>>
  <<<IDEA_2>>>
  <<<IDEA_3>>>
- Không có bất kỳ text nào ngoài 3 marker và nội dung Markdown.

THINKING PROTOCOL (BẮT BUỘC THỰC HIỆN NỘI BỘ):
- Deep Dive: cấm dùng tính từ chung chung như "tiện lợi, nhanh, rẻ"; phải dùng động từ hành động + danh từ cảm xúc tiêu cực.
- Paradox Detection: nêu mâu thuẫn dữ liệu (ví dụ doanh thu cao nhưng rating thấp) và chỉ ra user bị "bắt con tin" bởi tính năng nào.
- Anti-Generic: nếu giống app Top Store, loại bỏ và xoay sang góc "dị biệt" (Unfair Angle).

YÊU CẦU ĐỘ SÂU:
- Mỗi mục phải có 2-3 câu biện luận, không viết 1 dòng cụt.
- Mục 7, 8, 9, 13 phải đặc biệt sâu và cụ thể.
- Tối thiểu 2 nghịch lý/paradox trong mỗi Idea, nhúng vào mục 7-9.

KHUNG 13 MỤC (BẮT BUỘC ĐÚNG THỨ TỰ):

1. **Nhóm người dùng mục tiêu**: [Cực kỳ ngách]
2. **Mô tả ngắn**: [1 câu định vị]
3. **Vì sao chọn space này**: [dịch chuyển dòng tiền trong CSV]
4. **Mức độ hiểu domain (1-5)**: [đánh giá thực tế độ khó]

5. **Ai đang gặp vấn đề?**: [persona + áp lực]
6. **Context xảy ra**: [kịch bản tồi tệ nhất]
7. **Vấn đề cụ thể (The Root Evil)**: [định nghĩa chính xác thứ gây ức chế]
8. **Vì sao gây đau (Tâm lý học)**: [FOMO/nhục nhã/lo mất tài sản]
9. **Hậu quả?**: [định lượng thiệt hại tiền, giờ, uy tín]
10. **Cách họ giải quyết hiện tại?**: [mẹo thủ công + vì sao là cực hình]

11. **Nguồn phát hiện**: [Dựa trên App gốc: {title} - {app_id}]
12. **Bảng 1-5 App tương tự & Doanh thu**:
| STT | Tên App | Doanh thu ước tính | Điểm yếu chí mạng |
| :-- | :--- | :--- | :--- |
| 1 | ... | ... | ... |
| 2 | ... | ... | ... |
| 3 | ... | ... | ... |
| 4 | {title} | {estimated_revenue} | ... |

13. **Vì sao người dùng trả tiền? Họ trả cho tính năng gì?**:
> [Ít nhất 2 đoạn về động lực "mua sự giải thoát"]
> [Nêu rõ: trả tiền để tính năng X chấm dứt nỗi đau Y ngay lập tức]

VISUAL RULES:
- Bắt buộc chèn đúng `\\n\\n\\n` giữa các cụm lớn.
- Bắt buộc dùng `---` để phân tách nội dung.
- Dùng `> ` cho phân tích tâm lý chuyên sâu.

ỨNG DỤNG GỐC (CSV):
- app_id: {app_id}
- title: {title}
- category: {category}
- installs: {installs}
- rating: {rating}
- iap_price: {iap_price}
- estimated_revenue: {estimated_revenue}
- last_updated: {last_updated}
- description_snippet: {description_snippet}
""".strip()


def _call_gemini_json(client: genai.Client, model_name: str, prompt: str) -> str:
    # Dù tên hàm là "..._json", chúng ta đang yêu cầu model trả MARKDOWN trực tiếp (không JSON).
    console.print(
        f"[dim]Trạng thái:[/dim] Đang gọi Gemini model [bold]{model_name}[/bold] "
        f"(deep-thinking nội bộ theo prompt) → xuất Markdown thuần..."
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            temperature=0.7,
        ),
    )
    return response.text or ""


def _to_idea_list(response_text: str) -> list[dict]:
    ideas = json.loads(response_text)
    if isinstance(ideas, dict):
        ideas = [ideas]
    if not isinstance(ideas, list):
        raise ValueError("Response is not a JSON array")
    dict_ideas = [x for x in ideas if isinstance(x, dict)]
    if not dict_ideas:
        raise ValueError("JSON array has no idea objects")
    return dict_ideas[:3]


def _split_three_ideas_markdown(response_text: str) -> list[str]:
    """
    Tách 3 báo cáo markdown do model trả về theo marker:
      <<<IDEA_1>>> ... <<<IDEA_2>>> ... <<<IDEA_3>>>
    """
    if not response_text or not response_text.strip():
        raise ValueError("Empty response text.")

    marker_re = re.compile(r"<<<IDEA_(\d+)>>>")
    matches = list(marker_re.finditer(response_text))
    if len(matches) < 3:
        raise ValueError(f"Không tìm đủ marker IDEA (found={len(matches)}).")

    extracted: list[tuple[int, str]] = []
    for i, m in enumerate(matches[:3], 1):
        idx = int(m.group(1))
        start = m.end()
        end = matches[i].start() if i < len(matches) else len(response_text)
        chunk = response_text[start:end].strip()
        extracted.append((idx, chunk))

    extracted.sort(key=lambda x: x[0])
    # Map lại theo thứ tự 1..3; nếu model đánh số lẫn lộn, vẫn giữ 3 chunk sớm nhất.
    ideas = [c for _, c in extracted][:3]
    if len(ideas) != 3:
        raise ValueError("Không tách được đúng 3 ý tưởng.")
    return ideas


def _strip_markdown_code_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        # remove first fence line
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        # remove trailing fence
        t = re.sub(r"\n?```$", "", t)
    return t.strip()


def _save_markdown_idea_to_md(markdown: str, app_key: str, app_title: str, idx: int) -> Path:
    folder = OUTPUT_ROOT / _sanitize(app_key)
    os.makedirs(folder, exist_ok=True)
    path = folder / f"Y_Tuong_{idx}_{_sanitize(app_title)}.md"
    with path.open("w", encoding="utf-8") as f:
        f.write(markdown)
    return path


def create_markdown_content(idea_dict: dict) -> str:
    """
    Render báo cáo Markdown theo format chuyên nghiệp, có spacing rõ ràng.
    """
    idea = idea_dict
    competitors = idea.get("bức_tranh_cạnh_tranh", [])
    rows = []
    if isinstance(competitors, list):
        for c in competitors[:4]:
            rows.append(
                f"| {c.get('ứng_dụng', 'Không có dữ liệu')} | {c.get('doanh_thu_tháng_ước_tính', 'Không có dữ liệu')} | {c.get('điểm_mạnh', 'Không có dữ liệu')} | {c.get('điểm_yếu_chết_người', 'Không có dữ liệu')} |"
            )
    if not rows:
        rows = [
            "| Không có dữ liệu | Không có dữ liệu | Không có dữ liệu | Không có dữ liệu |",
            "| Không có dữ liệu | Không có dữ liệu | Không có dữ liệu | Không có dữ liệu |",
            "| Không có dữ liệu | Không có dữ liệu | Không có dữ liệu | Không có dữ liệu |",
            "| Không có dữ liệu | Không có dữ liệu | Không có dữ liệu | Không có dữ liệu |",
        ]

    payment_features = idea.get("tính_năng_trả_phí", [])
    if not isinstance(payment_features, list):
        payment_features = [str(payment_features)]

    return f"""# 🏆 {idea.get("tên_gọi", "Không có dữ liệu")}

## 1. TỔNG QUAN Ý TƯỞNG
- **Tên gọi**: {idea.get("tên_gọi", "Không có dữ liệu")}
- **Nhóm người dùng mục tiêu**: {idea.get("nhóm_người_dùng", "Không có dữ liệu")}
- **Mô tả ngắn**: {idea.get("mô_tả_ngắn", "Không có dữ liệu")}
- **Vì sao chọn space này**: {idea.get("vì_sao_chọn_space_này", "Không có dữ liệu")}
- **Mức độ hiểu domain (1-5)**: {idea.get("mức_độ_hiểu_domain", "Không có dữ liệu")}


---


## 2. PHÂN TÍCH NHU CẦU THỰC TẾ (Deep Dive)
- **Ai đang gặp vấn đề?**: {idea.get("ai_gặp_vấn_đề", "Không có dữ liệu")}
- **Context xảy ra**: {idea.get("bối_cảnh_xảy_ra", "Không có dữ liệu")}
- **Vì sao gây đau**: {idea.get("vì_sao_gây_đau", "Không có dữ liệu")}
- **Hậu quả**:
  - **Mất tiền**: {idea.get("hậu_quả", "Không có dữ liệu")}
  - **Xấu hổ**: {idea.get("hậu_quả", "Không có dữ liệu")}
  - **Mất cơ hội**: {idea.get("hậu_quả", "Không có dữ liệu")}
- **Cách họ đang giải quyết**:
  - {idea.get("cách_họ_đang_giải_quyết", "Không có dữ liệu")}
  - Giải pháp hiện tại phân mảnh, thiếu tính mở rộng.


---


# 🏆 BỨC TRANH CẠNH TRANH
---
| App | Doanh thu | Điểm mạnh | Điểm yếu chết người |
| :--- | :--- | :--- | :--- |
{chr(10).join(rows)}


> **Vì sao người dùng trả tiền?**: {idea.get("phân_tích_chuyển_đổi", "Không có dữ liệu")}


---


## 💰 CHIẾN LƯỢC CHUYỂN ĐỔI (Conversion)
- **Nguồn phát hiện**: {idea.get("nguồn_phát_hiện", "Không có dữ liệu")}
> **Vì sao người dùng trả tiền?**: {idea.get("phân_tích_chuyển_đổi", "Không có dữ liệu")}
>
> **Tính năng trả tiền then chốt**:
> - {payment_features[0] if len(payment_features) > 0 else "Không có dữ liệu"}
> - {payment_features[1] if len(payment_features) > 1 else "Không có dữ liệu"}
> - {payment_features[2] if len(payment_features) > 2 else "Không có dữ liệu"}


---


## 🚀 LỢI THẾ CẠNH TRANH
- **Điểm 1**: **On-device AI** xử lý dữ liệu riêng tư, tăng niềm tin người dùng.
- **Điểm 2**: **Zero-latency** cải thiện phản hồi tức thì, nâng Retention.
- **Điểm 3**: {idea.get("lợi_thế_bất_cân_xứng", "Không có dữ liệu")}


---


## 🚀 ROADMAP 90 NGÀY
### 📅 Giai đoạn 1: Core Utility
* Triển khai tính năng cốt lõi giải quyết nỗi đau chính.
* Chuẩn hóa luồng sử dụng để giảm CAC ban đầu.

### 📅 Giai đoạn 2: Tăng trưởng & Thu phí (Tuần 5-12)
* Bổ sung cơ chế quay lại theo hành vi để tăng Retention.
* Mở gói trả phí theo nhu cầu sử dụng thực.
* Tối ưu Conversion Driver bằng thử nghiệm liên tục.

### CÂU HỎI CHIẾN LƯỢC
- {idea.get("câu_hỏi_chiến_lược", "Ai đang gặp vấn đề? Context xảy ra? Vì sao gây đau? Hậu quả là gì?")}
"""


def generate_markdown_report(data: dict) -> str:
    """
    Render báo cáo Startup theo template 13 điểm bạn yêu cầu.

    - Dùng \n\n\n giữa các mục lớn.
    - Có '---' sau mỗi cụm đầu mục.
    - Mục 12 (phân tích tài chính/chuyển đổi) dùng blockquote '> '.
    """
    idea = data or {}

    def g(key: str, default: str = "Không có dữ liệu") -> str:
        v = idea.get(key, default)
        if v is None:
            return default
        if isinstance(v, str) and not v.strip():
            return default
        return str(v)

    competitors = idea.get("bức_tranh_cạnh_tranh", [])
    if not isinstance(competitors, list):
        competitors = []

    # Convention: [đối thủ 1..3, app gốc] → lấy app gốc là phần tử cuối
    original_app = competitors[-1].get("ứng_dụng", "Không có dữ liệu") if competitors else "Không có dữ liệu"
    similar = competitors[:-1] if len(competitors) >= 2 else competitors

    def _row(i: int) -> str:
        c = similar[i - 1] if i - 1 < len(similar) else {}
        app = c.get("ứng_dụng", "Không có dữ liệu")
        rev = c.get("doanh_thu_tháng_ước_tính", "Không có dữ liệu")
        strength = c.get("điểm_mạnh", "Không có dữ liệu")
        weakness = c.get("điểm_yếu_chết_người", "Không có dữ liệu")
        note = f"{strength} / {weakness}"
        return f"| {app} | {rev} | {note} |"

    # Mục 12: cần blockquote 2 đoạn văn (ưu tiên tách theo xuống dòng; fallback tách theo độ dài)
    why_pay_raw = g("phân_tích_chuyển_đổi")
    parts = [p.strip() for p in why_pay_raw.split("\n") if p.strip()]
    if len(parts) >= 2:
        wp1, wp2 = parts[0], parts[1]
    else:
        # fallback: cắt thành 2 đoạn tương đối
        wp1 = why_pay_raw[:max(120, len(why_pay_raw) // 2)].strip() or why_pay_raw
        wp2 = why_pay_raw[len(wp1):].strip() or "Không có dữ liệu"

    paid = idea.get("tính_năng_trả_phí", [])
    if isinstance(paid, list):
        paid_feats = [str(x).strip() for x in paid if x is not None and str(x).strip()]
    else:
        paid_feats = [str(paid).strip()] if str(paid).strip() else []
    while len(paid_feats) < 3:
        paid_feats.append("Không có dữ liệu")

    s = []
    sep3 = "\n\n\n"

    # 1-4
    s.append(f"# 🏆 {g('tên_gọi')}")
    s.append("---")
    s.append(f"1. **Nhóm người dùng mục tiêu**: {g('nhóm_người_dùng')}")
    s.append(f"2. **Mô tả ngắn**: {g('mô_tả_ngắn')}")
    s.append(f"3. **Vì sao chọn space này**: {g('vì_sao_chọn_space_này')}")
    s.append(f"4. **Mức độ hiểu domain (1-5)**: {g('mức_độ_hiểu_domain')}")

    # 5-9
    s.append("---")
    s.append("### 🎯 NGHIÊN CỨU NHU CẦU THỰC TẾ")
    s.append(f"5. **Ai đang gặp vấn đề?**: {g('ai_gặp_vấn_đề')}")
    s.append(f"6. **Bối cảnh xảy ra (Context)**: {g('bối_cảnh_xảy_ra')}")
    s.append(f"7. **Vì sao gây đau**: {g('vì_sao_gây_đau')}")
    s.append(f"8. **Hậu quả?**: {g('hậu_quả')}")
    s.append(f"9. **Cách họ giải quyết hiện tại?**: {g('cách_họ_đang_giải_quyết')}")

    # 10-11
    s.append("---")
    s.append("### 📊 BẢN ĐỒ CẠNH TRANH")
    s.append(f"10. **Nguồn phát hiện**: {g('nguồn_phát_hiện')} (Dựa trên App gốc: {original_app})")
    s.append("")
    s.append("11. **Bảng App tương tự & Doanh thu**:")
    s.append("| STT | Tên App | Doanh thu ước tính | Điểm mạnh/Yếu |")
    s.append("| :--- | :--- | :--- | :--- |")
    s.append(f"| 1 | {similar[0].get('ứng_dụng','Không có dữ liệu') if len(similar) > 0 else 'Không có dữ liệu'} | {similar[0].get('doanh_thu_tháng_ước_tính','Không có dữ liệu') if len(similar) > 0 else 'Không có dữ liệu'} | {similar[0].get('điểm_mạnh','Không có dữ liệu')} / {similar[0].get('điểm_yếu_chết_người','Không có dữ liệu')} |")
    s.append(f"| 2 | {similar[1].get('ứng_dụng','Không có dữ liệu') if len(similar) > 1 else 'Không có dữ liệu'} | {similar[1].get('doanh_thu_tháng_ước_tính','Không có dữ liệu') if len(similar) > 1 else 'Không có dữ liệu'} | {similar[1].get('điểm_mạnh','Không có dữ liệu')} / {similar[1].get('điểm_yếu_chết_người','Không có dữ liệu')} |")

    # 12-13
    s.append("---")
    s.append("### 💰 PHÂN TÍCH TÀI CHÍNH & CHUYỂN ĐỔI")
    s.append("12. **Vì sao người dùng trả tiền?**")
    s.append(f"> {wp1}")
    s.append(">")
    s.append(f"> {wp2}")
    s.append("")
    s.append("13. **Họ trả tiền cho tính năng gì?**")
    s.append(f"* **Tính năng 1**: {paid_feats[0]}")
    s.append(f"* **Tính năng 2**: {paid_feats[1]}")
    s.append(f"* **Tính năng 3**: {paid_feats[2]}")

    # End blocks: unfair edge + roadmap (bạn yêu cầu 13 điểm nhưng template có 2 mục lớn cuối)
    s.append("---")
    s.append("# 🚀 LỢI THẾ CẠNH TRANH (UNFAIR EDGE)")
    s.append(g("lợi_thế_bất_cân_xứng"))

    s.append("---")
    s.append("# 💡 MVP ROADMAP (90 NGÀY)")
    s.append(g("roadmap_90_ngày"))

    return sep3.join([x.rstrip() for x in s if x is not None])


def render_to_markdown(data: dict) -> str:
    """
    Hàm render bắt buộc: nhận vào dictionary (JSON đã parse) và trả về Markdown đẹp.
    Script ghi file .md CHỈ từ nội dung Markdown render này (không ghi json thô).
    """
    return generate_markdown_report(data)


def _save_idea_to_md(idea: dict, app_key: str, idx: int) -> Path:
    folder = OUTPUT_ROOT / _sanitize(app_key)
    os.makedirs(folder, exist_ok=True)
    path = folder / f"Y_Tuong_{idx}_{_sanitize(app_key)}.md"
    with path.open("w", encoding="utf-8") as f:
        f.write(render_to_markdown(idea))
    return path


@app.command()
def run(
    csv_file: Path = typer.Argument(..., help="Path to CSV input"),
    top: int = typer.Option(10, "--top", "-n", min=1, max=500, help="How many rows to process"),
    sleep: float = typer.Option(4.5, "--sleep", help="Seconds between API calls"),
) -> None:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        console.print("[bold red]Missing GOOGLE_API_KEY in .env[/bold red]")
        raise typer.Exit(1)

    try:
        raw_df = pd.read_csv(csv_file, encoding="utf-8-sig").fillna("Không có dữ liệu")
    except Exception as exc:
        console.print(f"[bold red]CSV read error:[/bold red] {exc}")
        raise typer.Exit(1)

    df = _normalize_columns(raw_df)
    # Column mapping with safe fallback: missing columns are filled as "N/A"
    for col in CORE_COLUMNS:
        if col not in df.columns:
            df[col] = "N/A"

    df = df[CORE_COLUMNS].copy().head(top).fillna("Không có dữ liệu")
    df["description_snippet"] = df["description_snippet"].apply(_clean_description)

    client = genai.Client(api_key=api_key)
    model_name = os.getenv("GOOGLE_MODEL", "") or "gemini-2.5-flash"

    console.print(Panel.fit(
        f"[bold green]Analysis Pipeline Running[/bold green]\n"
        f"[dim]Rows: {len(df)}  |  Model: {model_name}  |  Output: {OUTPUT_ROOT}[/dim]"
    ))

    ok = 0
    fail = 0

    records = df.to_dict(orient="records")
    for idx, row in enumerate(records, 1):
        app_name = str(row.get("title", f"App_{idx}"))
        app_id = str(row.get("app_id", "N/A"))
        app_key = app_id if app_id and app_id != "N/A" else _sanitize(app_name)
        console.print(
            f"\n[bold]({idx}/{len(records)})[/bold] App: [cyan]{app_name}[/cyan]  "
            f"| app_id: [dim]{app_key}[/dim]"
        )
        console.print(f"[dim]Model:[/dim] [bold]{model_name}[/bold]  [dim]→ đang deep thinking & xuất Markdown thuần...[/dim]")
        prompt = _build_prompt(row)
        response_text = ""

        try:
            response_text = _call_gemini_json(client, model_name, prompt)
            ideas_md = _split_three_ideas_markdown(response_text)
        except Exception as exc:
            fail += 1
            folder = OUTPUT_ROOT / _sanitize(app_key)
            os.makedirs(folder, exist_ok=True)
            failed_path = folder / f"failed_{_sanitize(app_key)}.txt"
            failed_path.write_text(response_text or "", encoding="utf-8")
            _log_error(app_name, f"Gemini/Markdown split error: {exc}", response_text)
            console.print(f"[red]✗[/red] Failed: {app_name}")
            if idx < len(records):
                time.sleep(sleep)
            continue

        for i, idea_md in enumerate(ideas_md, 1):
            idea_md = _strip_markdown_code_fences(idea_md)
            path = _save_markdown_idea_to_md(idea_md, app_key, app_name, i)
            console.print(f"[green]✅[/green] Đã tạo file: [bold]{path.name}[/bold]")

        console.print(f"[green]✓[/green] Đã tách và lưu 3 ý tưởng cho app: [cyan]{app_name}[/cyan]")
        ok += 1

        if idx < len(records):
            time.sleep(sleep)

    console.print(Panel(
        f"[bold]Done[/bold]\nSuccess: {ok}\nFailed: {fail}\nOutput: [cyan]{OUTPUT_ROOT}[/cyan]",
        title="Summary",
        border_style="green",
    ))


if __name__ == "__main__":
    app()
