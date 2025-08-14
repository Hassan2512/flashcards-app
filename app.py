import os
import io
import json
import textwrap
import csv
from typing import List, Dict

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from PyPDF2 import PdfReader
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm

# -------------------- Setup --------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

st.set_page_config(page_title="📚 Flash Card Generator", page_icon="🃏", layout="wide")

# Minimal CSS polish
st.markdown("""
<style>
  .summary-box {background:#f8fafc; border:1px solid #e5e7eb; border-radius:12px; padding:14px;}
  .pill {display:inline-block; padding:2px 8px; border:1px solid #e5e7eb; border-radius:999px; font-size:.85rem; background:#fff;}
  .muted { color:#6b7280; }
</style>
""", unsafe_allow_html=True)

st.title("📚 Flash Card Generator")
st.caption("Upload a PDF/TXT or paste your notes → summarize → generate Q&A flashcards. Clean UI + downloads (CSV/JSON/PDF).")

# -------------------- Sidebar --------------------
with st.sidebar:
    st.subheader("⚙️ Settings")
    model = st.selectbox("OpenAI model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], index=0)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
    num_cards = st.slider("Number of flashcards", 3, 30, 8, 1)
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
    st.markdown("---")
    st.markdown("**Input source**")
    uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    st.caption("Limit ~200MB • PDF, TXT")

# -------------------- Helpers --------------------
def extract_text(file) -> str:
    """Extract text from PDF/TXT upload."""
    if file is None:
        return ""
    name = file.name.lower()
    if name.endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        text = []
        for pg in reader.pages:
            try:
                text.append(pg.extract_text() or "")
            except Exception:
                pass
        return "\n".join(text)
    return ""

def safe_trim(s: str, max_chars: int = 12000) -> str:
    s = s.replace("\r", " ")
    s = "\n".join(line.strip() for line in s.splitlines() if line.strip())
    return s[:max_chars]

def call_chat(messages: List[Dict]) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content

def summarize_text(content: str) -> str:
    prompt = textwrap.dedent(f"""
    Summarize the following content into concise study notes using short bullets
    and mini-sections (markdown is fine). Keep it focused and high-signal.

    === CONTENT START ===
    {content}
    === CONTENT END ===
    """).strip()
    return call_chat([{"role": "user", "content": prompt}])

def make_flashcards(summary_md: str, count: int, difficulty: str) -> List[Dict[str, str]]:
    prompt = textwrap.dedent(f"""
    You are a top-tier study assistant.
    Based on the SUMMARY below, create exactly {count} flashcards at **{difficulty}** difficulty.
    Respond **ONLY** with a valid JSON array of objects, like:
    [{{"question":"...","answer":"..."}}, ...]

    Rules:
    - One concept per question, concise and precise.
    - Answers should be correct and explanatory, bullets allowed.
    - No extra commentary or code fences.
    - Use the same language as the SUMMARY (English).

    === SUMMARY ===
    {summary_md}
    """).strip()
    raw = call_chat([{"role": "user", "content": prompt}])
    return parse_json_array(raw)

def parse_json_array(raw: str) -> List[Dict[str, str]]:
    """Extract and parse the first JSON array from the model output."""
    raw = raw.strip()
    # Fast path
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return normalize_cards(data)
    except Exception:
        pass
    # Fallback: try to locate the first [...] block
    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(raw[start:end+1])
            if isinstance(data, list):
                return normalize_cards(data)
        except Exception:
            pass
    # Last resort: empty list
    return []

def normalize_cards(items) -> List[Dict[str, str]]:
    cards = []
    for it in items:
        q = (it.get("question") if isinstance(it, dict) else None) or ""
        a = (it.get("answer") if isinstance(it, dict) else None) or ""
        q, a = q.strip(), a.strip()
        if q and a:
            cards.append({"question": q, "answer": a})
    return cards

def csv_bytes(cards: List[Dict[str, str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["question", "answer"])
    for c in cards:
        writer.writerow([c["question"], c["answer"]])
    return buf.getvalue().encode("utf-8-sig")

def json_bytes(cards: List[Dict[str, str]]) -> bytes:
    return json.dumps(cards, ensure_ascii=False, indent=2).encode("utf-8")

def pdf_bytes(cards: List[Dict[str, str]], title: str = "Flashcards") -> bytes:
    """Create a simple, clean PDF using reportlab."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    margin = 2 * cm
    y = height - margin

    def draw_line(text, fsize=11, leading=14):
        nonlocal y
        wrapped = []
        max_width = width - 2 * margin
        # manual wrap
        words = text.split()
        line = ""
        for w in words:
            test = (line + " " + w).strip()
            if c.stringWidth(test, "Helvetica", fsize) <= max_width:
                line = test
            else:
                wrapped.append(line)
                line = w
        if line:
            wrapped.append(line)
        for ln in wrapped:
            if y < margin + leading:
                c.showPage()
                y = height - margin
                c.setFont("Helvetica", fsize)
            c.drawString(margin, y, ln)
            y -= leading

    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, title)
    y -= 24

    c.setFont("Helvetica", 11)
    for i, card in enumerate(cards, start=1):
        draw_line(f"Q{i}: {card['question']}", fsize=12, leading=15)
        draw_line(f"A{i}: {card['answer']}", fsize=11, leading=14)
        y -= 8
        if y < margin + 20:
            c.showPage()
            y = height - margin
            c.setFont("Helvetica", 11)

    c.save()
    buffer.seek(0)
    return buffer.read()

# -------------------- Main UI --------------------
st.markdown("### Input")
text_area = st.text_area("✏️ Or paste your text here:", height=180, placeholder="Paste notes or content here...")

# Compute input text
raw_text = (extract_text(uploaded) if uploaded else "") or text_area
raw_text = safe_trim(raw_text)

colA, colB = st.columns([0.5, 0.5])
with colA:
    run = st.button("🧠 Summarize & Generate Flashcards", type="primary")
with colB:
    st.markdown(f"<span class='pill'>Difficulty: {difficulty}</span> <span class='pill'>Cards: {num_cards}</span>", unsafe_allow_html=True)

summary = ""
flashcards: List[Dict[str, str]] = []

if run:
    if not raw_text.strip():
        st.warning("Please upload a file or paste some text first.")
        st.stop()

    with st.spinner("Summarizing your content…"):
        summary = summarize_text(raw_text)

    st.markdown("### Summary")
    st.markdown(f"<div class='summary-box'>{summary}</div>", unsafe_allow_html=True)

    with st.spinner("Generating flashcards from the summary…"):
        flashcards = make_flashcards(summary, num_cards, difficulty)

    if not flashcards:
        st.error("I couldn’t parse any flashcards from the model’s response. Try again or reduce the number of cards.")
        st.stop()

    st.success(f"Generated {len(flashcards)} flashcards ✅")
    st.markdown("---")

    # Downloads
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("⬇️ Download CSV", data=csv_bytes(flashcards), file_name="flashcards.csv", mime="text/csv")
    with c2:
        st.download_button("⬇️ Download JSON", data=json_bytes(flashcards), file_name="flashcards.json", mime="application/json")
    with c3:
        st.download_button("⬇️ Download PDF", data=pdf_bytes(flashcards, "Flashcards"), file_name="flashcards.pdf", mime="application/pdf")

    st.markdown("### 📌 Flashcards")
    for i, fc in enumerate(flashcards, start=1):
        with st.expander(f"Q{i}: {fc['question']}"):
            st.markdown(fc["answer"])

st.markdown("---")
st.caption("Built with Streamlit + OpenAI API")
