import streamlit as st
from transformers import pipeline
import math

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VeritasAI · Hallucination Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ──────────────────────────────────────────────────────────────────
MAX_CHARS  = 1800   # ~512 tokens ≈ ~1800 characters (conservative)
WARN_CHARS = 1400   # yellow warning before hard limit

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace !important; }
.stApp { background: #0a0e1a; color: #e2e8f0; }
.main-title {
    font-family: 'Space Mono', monospace; font-size: 2.8rem; font-weight: 700;
    background: linear-gradient(135deg, #60a5fa, #a78bfa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; text-align: center; margin-bottom: 0.2rem;
}
.main-subtitle {
    color: #64748b; font-size: 1rem; letter-spacing: 0.15em;
    text-transform: uppercase; text-align: center;
}
.result-card {
    border-radius: 12px; padding: 1.5rem; margin-top: 1rem;
    border: 1px solid; font-family: 'Space Mono', monospace;
}
.result-entailment    { background: rgba(52,211,153,0.08);  border-color: #34d399; color: #34d399; }
.result-contradiction { background: rgba(248,113,113,0.08); border-color: #f87171; color: #f87171; }
.result-neutral       { background: rgba(251,191,36,0.08);  border-color: #fbbf24; color: #fbbf24; }
.section-label {
    font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.12em;
    color: #94a3b8; margin-bottom: 0.4rem; font-weight: 600;
}
.sidebar-badge {
    background: linear-gradient(135deg, #1e40af, #7c3aed);
    border-radius: 8px; padding: 0.8rem 1rem; margin-bottom: 1rem;
    font-family: 'Space Mono', monospace; font-size: 0.8rem;
}
div[data-testid="stTextArea"] textarea {
    background: #0f172a !important; border: 1px solid #1e293b !important;
    border-radius: 10px !important; color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important; font-size: 0.95rem !important;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: #60a5fa !important;
    box-shadow: 0 0 0 2px rgba(96,165,250,0.15) !important;
}
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    color: white !important; border: none !important; border-radius: 10px !important;
    padding: 0.7rem 2rem !important; font-family: 'Space Mono', monospace !important;
    font-size: 0.9rem !important; font-weight: 700 !important;
    letter-spacing: 0.05em !important; width: 100% !important; transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
.char-ok   { color: #34d399; font-size: 0.75rem; text-align: right; }
.char-warn { color: #fbbf24; font-size: 0.75rem; text-align: right; }
.char-over { color: #f87171; font-size: 0.75rem; text-align: right; }
.gauge-wrap { display: flex; flex-direction: column; align-items: center; padding: 0.5rem 0; }
.gauge-label { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em; color: #94a3b8; margin-top: 4px; }
hr { border-color: #1e293b !important; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
def char_counter_html(text: str, label: str) -> str:
    n = len(text)
    if n > MAX_CHARS:
        cls, note = "char-over", f"⛔ {n}/{MAX_CHARS} — exceeds limit, will be truncated"
    elif n > WARN_CHARS:
        cls, note = "char-warn", f"⚠️ {n}/{MAX_CHARS} — approaching 512-token limit"
    else:
        cls, note = "char-ok", f"✅ {n}/{MAX_CHARS} chars"
    return f"<div class='{cls}'>{label}: {note}</div>"


def gauge_svg(pct: float, color: str, label: str) -> str:
    """Half-circle SVG gauge for a 0–1 confidence score."""
    pct = max(0.0, min(1.0, pct))
    r   = 54
    arc = math.pi * r          # half-circle arc length
    dash = pct * arc
    gap  = arc - dash
    return f"""
    <div class='gauge-wrap'>
      <svg width='140' height='82' viewBox='0 0 140 82'>
        <path d='M 16 70 A {r} {r} 0 0 1 124 70'
              fill='none' stroke='#1e293b' stroke-width='10' stroke-linecap='round'/>
        <path d='M 16 70 A {r} {r} 0 0 1 124 70'
              fill='none' stroke='{color}' stroke-width='10' stroke-linecap='round'
              stroke-dasharray='{dash:.2f} {gap:.2f}' stroke-dashoffset='0'/>
        <text x='70' y='62' text-anchor='middle'
              font-family='Space Mono, monospace'
              font-size='15' font-weight='700' fill='{color}'>
          {pct*100:.1f}%
        </text>
      </svg>
      <div class='gauge-label'>{label}</div>
    </div>
    """

# ── Demo scenarios (dropdown) ──────────────────────────────────────────────────
DEMO_SCENARIOS = {
    "— Select a demo scenario —": {"ref": "", "claim": ""},
    "✅ Scenario 1 · True Claim (Entailment)": {
        "ref": (
            "The Knowledge Discovery in Databases (KDD) process involves several stages: "
            "data cleaning, data integration, data selection, data transformation, data mining, "
            "pattern evaluation, and knowledge presentation."
        ),
        "claim": "KDD includes a data cleaning step as part of its multi-stage pipeline.",
    },
    "❌ Scenario 2 · Hallucination (Contradiction)": {
        "ref":   "The final exam will be conducted in Lab 1 on the third floor of the engineering building.",
        "claim": "Students should report to Lab 5 for the final examination.",
    },
    "❓ Scenario 3 · Unrelated Claim (Neutral)": {
        "ref":   "Mumbai is a densely populated coastal city and the financial capital of India.",
        "claim": "The moon is a natural satellite that completes one orbit around the Earth every 27 days.",
    },
}

# ── Load NLI model (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_nli_model():
    return pipeline(
        "zero-shot-classification",
        model="valhalla/distilbart-mnli-12-1",
    )

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div class='sidebar-badge'>🛡️ VeritasAI v2.0<br>"
        "<span style='color:#94a3b8;font-size:0.7rem;'>Real-time Hallucination Shield</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown("### 🎬 Demo Scenarios")
    selected_scenario = st.selectbox(
        "Choose a pre-loaded example:",
        list(DEMO_SCENARIOS.keys()),
        index=0,
        help="Auto-fills both text areas for a live demo",
    )

    st.markdown("---")
    st.markdown("### 🧠 How It Works")
    st.markdown("""
1. **Select** a scenario or paste your own text
2. **Enter** the AI-generated claim
3. **Click** Verify — the NLI model classifies the relationship

---
**Labels:**
- 🟢 **Entailment** — Claim is supported
- 🔴 **Contradiction** — Claim is a hallucination
- 🟡 **Neutral** — No clear evidence
    """)

    st.markdown("---")
    st.markdown("### ⚠️ Input Limits")
    st.info(
        f"Max **{MAX_CHARS}** chars per field (~512 tokens). "
        "Live character counters appear below each text area. "
        "Text over the limit is blocked by the input field itself."
    )

    st.markdown("---")
    st.markdown("### 🏗️ Architecture")
    st.markdown("""
- **Model:** `valhalla/distilbart-mnli-12-1`
- **Task:** Natural Language Inference
- **Framework:** HuggingFace Transformers
- **UI:** Streamlit
    """)

# ── Main header ────────────────────────────────────────────────────────────────
st.markdown("<div class='main-title'>🛡️ VeritasAI</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='main-subtitle'>Real-time Hallucination Shield · NLI-powered Fact Checker</div>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Pre-fill from dropdown ─────────────────────────────────────────────────────
scenario_data = DEMO_SCENARIOS[selected_scenario]
default_ref   = scenario_data["ref"]
default_claim = scenario_data["claim"]

# ── Input columns ──────────────────────────────────────────────────────────────
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown(
        "<div class='section-label'>📄 Trusted Source (Ground Truth / Reference)</div>",
        unsafe_allow_html=True,
    )
    reference = st.text_area(
        label="trusted_source",
        value=default_ref,
        placeholder="Paste the verified, trusted reference text here…",
        height=200,
        label_visibility="collapsed",
        max_chars=MAX_CHARS,
    )
    # Live character counter
    st.markdown(char_counter_html(reference, "Reference"), unsafe_allow_html=True)

with col2:
    st.markdown(
        "<div class='section-label'>🤖 AI-Generated Claim (Text to Verify)</div>",
        unsafe_allow_html=True,
    )
    claim = st.text_area(
        label="ai_claim",
        value=default_claim,
        placeholder="Paste the AI-generated statement to verify here…",
        height=200,
        label_visibility="collapsed",
        max_chars=MAX_CHARS,
    )
    st.markdown(char_counter_html(claim, "Claim"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Verify button ──────────────────────────────────────────────────────────────
_, btn_col, _ = st.columns([2, 1, 2])
with btn_col:
    verify_btn = st.button("🔍 VERIFY CLAIM")

# ── Inference & output ─────────────────────────────────────────────────────────
if verify_btn:

    # ── Error handling: empty inputs ───────────────────────────────────────────
    errors = []
    if not reference.strip():
        errors.append("**Trusted Source** cannot be empty. Please paste a reference text.")
    if not claim.strip():
        errors.append("**AI-Generated Claim** cannot be empty. Please enter a claim to verify.")

    if errors:
        for err in errors:
            st.error(f"⛔ {err}")
        st.stop()

    # ── Warning: inputs near/over token limit ──────────────────────────────────
    near_limit_fields = []
    if len(reference) > WARN_CHARS:
        near_limit_fields.append("Reference")
    if len(claim) > WARN_CHARS:
        near_limit_fields.append("Claim")

    if near_limit_fields:
        st.warning(
            f"⚠️ **{' and '.join(near_limit_fields)}** "
            f"{'is' if len(near_limit_fields)==1 else 'are'} near the 512-token model limit. "
            "The model truncates internally — results may be less accurate for very long texts."
        )

    # ── Run NLI (wrapped in try/except for runtime errors) ────────────────────
    try:
        with st.spinner("🧠 Running NLI inference… analysing semantic relationship…"):
            nli = load_nli_model()
            candidate_labels = ["entailment", "contradiction", "neutral"]
            result = nli(
                sequences=claim.strip(),
                candidate_labels=candidate_labels,
                hypothesis_template="This text {}s the premise: " + reference.strip(),
            )
        scores    = dict(zip(result["labels"], result["scores"]))
        top_label = result["labels"][0]
        top_score = result["scores"][0]

    except MemoryError:
        st.error(
            "🚨 **Out of memory.** Try using shorter texts or restart the app to free up RAM."
        )
        st.stop()
    except Exception as exc:
        st.error(
            f"🚨 **Inference failed:** `{exc}`\n\n"
            "Possible causes: model not yet downloaded, insufficient RAM, or corrupt input. "
            "Try shortening the text or restarting the app."
        )
        st.stop()

    # ── Result card ────────────────────────────────────────────────────────────
    label_cfg = {
        "entailment":    ("result-entailment",    "✅", "FACTUAL — Supported by Evidence"),
        "contradiction": ("result-contradiction",  "❌", "HALLUCINATION — Contradicts Evidence"),
        "neutral":       ("result-neutral",        "⚠️", "UNCERTAIN — No Clear Evidence Found"),
    }
    css_class, icon, headline = label_cfg[top_label]

    st.markdown(f"""
    <div class='result-card {css_class}'>
        <div style='font-size:1.8rem;margin-bottom:0.4rem;'>{icon}</div>
        <div style='font-size:1.2rem;font-weight:700;'>{headline}</div>
        <div style='font-size:0.8rem;margin-top:0.5rem;opacity:0.75;'>
            Model verdict: <b>{top_label.upper()}</b> &nbsp;·&nbsp;
            Top confidence: <b>{top_score*100:.1f}%</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Gauge charts ──────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>📊 Confidence Gauges</div>", unsafe_allow_html=True)

    gauge_colors = {
        "entailment":    "#34d399",
        "contradiction": "#f87171",
        "neutral":       "#fbbf24",
    }
    gauge_labels = {
        "entailment":    "🟢 Entailment",
        "contradiction": "🔴 Contradiction",
        "neutral":       "🟡 Neutral",
    }

    g1, g2, g3 = st.columns(3)
    for col, lbl in zip([g1, g2, g3], ["entailment", "contradiction", "neutral"]):
        col.markdown(
            gauge_svg(scores.get(lbl, 0.0), gauge_colors[lbl], gauge_labels[lbl]),
            unsafe_allow_html=True,
        )

    # ── st.progress bars ──────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>📈 Probability Bars</div>", unsafe_allow_html=True)

    b1, b2, b3 = st.columns(3)
    for col, lbl, display in zip(
        [b1, b2, b3],
        ["entailment", "contradiction", "neutral"],
        ["🟢 Entailment", "🔴 Contradiction", "🟡 Neutral"],
    ):
        pct = scores.get(lbl, 0.0)
        col.metric(label=display, value=f"{pct*100:.1f}%")
        col.progress(float(pct))

    # ── Raw JSON output ────────────────────────────────────────────────────────
    with st.expander("🔬 View Raw Model Output"):
        st.json({
            "model":            "valhalla/distilbart-mnli-12-1",
            "premise_chars":    len(reference),
            "hypothesis_chars": len(claim),
            "premise_words":    len(reference.split()),
            "hypothesis_words": len(claim.split()),
            "scores":           {lbl: round(scores[lbl], 4) for lbl in candidate_labels},
            "verdict":          top_label,
            "confidence":       round(top_score, 4),
        })

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#475569;font-size:0.78rem;'>"
    "VeritasAI v2.0 · Built with 🤗 Transformers + Streamlit · "
    "Model: valhalla/distilbart-mnli-12-1"
    "</div>",
    unsafe_allow_html=True,
)
