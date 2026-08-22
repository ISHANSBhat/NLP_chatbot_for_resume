"""
Recruiter AI — Streamlit Frontend
Calls the FastAPI backend for all NLP / matching / RAG operations.
"""

import streamlit as st
import requests
import json
import os

# ───────────────────────── CONFIG ─────────────────────────

st.set_page_config(
    page_title="Recruiter AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────── CUSTOM CSS & FONTS ─────────────────────────

# Load Inter and Material Symbols Rounded fonts from Google Fonts
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200" rel="stylesheet">
    """,
    unsafe_allow_html=True,
)

st.markdown("""
<style>
/* ---------- Global Typography ---------- */
html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* ---------- Fix Material Symbols Icons Rendering ---------- */
[data-testid="stIconMaterial"],
span[data-testid="stIconMaterial"],
[data-testid="stIconEmoji"],
.material-symbols-rounded,
[class*="material-symbols"],
.ed4y4ls0,
[class*="ed4y4ls0"] {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
    font-weight: normal !important;
    font-style: normal !important;
    font-size: inherit;
    line-height: 1 !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    display: inline-flex !important;
    white-space: nowrap !important;
    word-wrap: normal !important;
    direction: ltr !important;
    font-feature-settings: 'liga' 1 !important;
    -webkit-font-feature-settings: 'liga' 1 !important;
    -webkit-font-smoothing: antialiased !important;
    visibility: visible !important;
    opacity: 1 !important;
}

/* ---------- Main background gradient ---------- */
.stApp {
    background: linear-gradient(135deg, #0d0b22 0%, #151538 40%, #1f1f3a 100%);
    color: #e2e8f0;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #100f26 0%, #181838 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e0e0ff;
}

/* ---------- Cards ---------- */
.card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(12px);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.card:hover {
    transform: translateY(-2px);
    border-color: rgba(129, 140, 248, 0.35);
    box-shadow: 0 8px 30px rgba(99, 102, 241, 0.15);
}

/* ---------- Badges & Tags ---------- */
.tag {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 18px;
    font-size: 0.82rem;
    font-weight: 500;
    margin: 3px 4px 3px 0;
    letter-spacing: 0.02em;
}
.tag-green  { background: rgba(52, 211, 153, 0.18); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.35); }
.tag-red    { background: rgba(248, 113, 113, 0.18); color: #fca5a5; border: 1px solid rgba(248, 113, 113, 0.35); }
.tag-blue   { background: rgba(96, 165, 250, 0.18);  color: #93c5fd; border: 1px solid rgba(96, 165, 250, 0.35); }
.tag-purple { background: rgba(167, 139, 250, 0.18); color: #c4b5fd; border: 1px solid rgba(167, 139, 250, 0.35); }
.tag-amber  { background: rgba(251, 191, 36, 0.18);  color: #fcd34d; border: 1px solid rgba(251, 191, 36, 0.35); }

/* ---------- Score badge ---------- */
.score-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
}
.score-high   { color: #34d399; }
.score-medium { color: #fbbf24; }
.score-low    { color: #f87171; }

/* ---------- Section header ---------- */
.section-header {
    font-size: 0.92rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin-bottom: 0.6rem;
    margin-top: 1rem;
}

/* ---------- Hero text ---------- */
.hero {
    font-size: 2.1rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818cf8 0%, #c084fc 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
    line-height: 1.2;
}
.hero-sub {
    font-size: 1rem;
    color: #94a3b8;
    margin-bottom: 1.5rem;
}

/* ---------- Progress bar override ---------- */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #6366f1, #a855f7) !important;
    border-radius: 8px;
}

/* ---------- Button styling ---------- */
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.5rem 1.4rem !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 18px rgba(99, 102, 241, 0.4) !important;
}

/* ---------- Text area styling ---------- */
.stTextArea textarea {
    background: rgba(255, 255, 255, 0.035) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-family: inherit !important;
}
.stTextArea textarea:focus {
    border-color: #818cf8 !important;
    box-shadow: 0 0 0 1px #818cf8 !important;
}

/* ---------- Role card ---------- */
.role-card {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.09) 0%, rgba(139, 92, 246, 0.07) 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 14px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.85rem;
}
.role-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #e0e7ff;
}
.role-score {
    font-size: 1.05rem;
    font-weight: 700;
}

/* ---------- Candidate rank ---------- */
.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border-radius: 50%;
    font-weight: 800;
    font-size: 0.95rem;
    margin-right: 12px;
    flex-shrink: 0;
}
.rank-1 { background: linear-gradient(135deg, #fbbf24, #f59e0b); color: #1a1a2e; }
.rank-2 { background: linear-gradient(135deg, #cbd5e1, #94a3b8); color: #1a1a2e; }
.rank-3 { background: linear-gradient(135deg, #d97706, #b45309); color: #ffffff; }
.rank-other { background: rgba(255, 255, 255, 0.12); color: #94a3b8; }

/* ---------- LLM answer box ---------- */
.llm-answer {
    background: rgba(99, 102, 241, 0.08);
    border-left: 4px solid #818cf8;
    border-radius: 0 12px 12px 0;
    padding: 1.25rem 1.5rem;
    margin: 1rem 0;
    color: #e2e8f0;
    line-height: 1.7;
    font-size: 0.96rem;
}
</style>
""", unsafe_allow_html=True)


# ───────────────────────── HELPERS ─────────────────────────

def api_url():
    return st.session_state.get("api_base", "http://localhost:8765").rstrip("/")


def safe_post(endpoint: str, payload=None, files=None):
    """POST with friendly error handling — never crashes the UI."""
    try:
        url = f"{api_url()}{endpoint}"
        if files:
            r = requests.post(url, files=files, timeout=120)
        else:
            r = requests.post(url, json=payload, timeout=120)
        if r.status_code == 503:
            st.error(f"Service Unavailable (503): {r.json().get('detail', 'Backend or local Ollama LLM is unavailable.')}")
            return None
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to backend at **{api_url()}**. Please verify FastAPI is running.")
        return None
    except requests.exceptions.Timeout:
        st.error("Request timed out. The server or local model may be processing a heavy load.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"HTTP Error {r.status_code}: {e}")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def safe_get(endpoint: str):
    try:
        r = requests.get(f"{api_url()}{endpoint}", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def render_tags(terms, css_class="tag-blue"):
    if not terms:
        return "<span style='color:rgba(255,255,255,0.3);font-style:italic;font-size:0.85rem;'>None detected</span>"
    return " ".join(f'<span class="tag {css_class}">{t}</span>' for t in terms)


def score_color_class(score):
    if score >= 60:
        return "score-high"
    elif score >= 35:
        return "score-medium"
    return "score-low"


def render_profile(profile, title="Candidate Extracted Profile"):
    """Render profile breakdown cards (Skills, Technologies, Languages)."""
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        skills = profile.get("skills", [])
        st.markdown(
            f'<div class="card"><strong style="color:#c4b5fd;">Skills ({len(skills)})</strong><br/><div style="margin-top:0.4rem;">{render_tags(skills, "tag-purple")}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        techs = profile.get("technologies", [])
        st.markdown(
            f'<div class="card"><strong style="color:#93c5fd;">Technologies ({len(techs)})</strong><br/><div style="margin-top:0.4rem;">{render_tags(techs, "tag-blue")}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        langs = profile.get("languages", [])
        st.markdown(
            f'<div class="card"><strong style="color:#6ee7b7;">Languages ({len(langs)})</strong><br/><div style="margin-top:0.4rem;">{render_tags(langs, "tag-green")}</div></div>',
            unsafe_allow_html=True,
        )


def render_role_suggestions(roles):
    """Render suggested role cards."""
    st.markdown('<div class="section-header">Top Role Matches</div>', unsafe_allow_html=True)
    for role in roles:
        score_pct = round(role["match_score"] * 100, 1)
        sc = score_color_class(score_pct)
        matched_html = render_tags(role.get('matched_terms', []), 'tag-green')
        missing_html = render_tags(role.get('missing_terms', []), 'tag-red')
        st.markdown(f"""
        <div class="role-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span class="role-title">{role['role']}</span>
                <span class="role-score {sc}">{score_pct}% Match</span>
            </div>
            <div style="margin-top:0.6rem;">
                <span style="color:#94a3b8;font-size:0.83rem;font-weight:600;">Matched:</span> {matched_html}
            </div>
            <div style="margin-top:0.35rem;">
                <span style="color:#94a3b8;font-size:0.83rem;font-weight:600;">Missing:</span> {missing_html}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ───────────────────────── SIDEBAR ─────────────────────────

with st.sidebar:
    st.markdown('<div class="hero" style="font-size:1.6rem;margin-bottom:0.1rem;">Recruiter AI</div>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub" style="font-size:0.85rem;margin-bottom:1rem;">Local NLP + Ollama AI Recruiting Assistant</p>', unsafe_allow_html=True)

    st.markdown("---")
    if "api_base" not in st.session_state:
        st.session_state["api_base"] = "http://localhost:8765"

    st.session_state["api_base"] = st.text_input(
        "Backend API URL",
        value=st.session_state["api_base"],
        help="Change this if FastAPI is running on a different port (e.g. 8000 or 8765)",
    )

    # Health check
    health = safe_get("/health")
    if health:
        gliner_status = "ON" if health.get("gliner_enabled") else "OFF (Taxonomy Only)"
        st.success(f"Backend: Online | GLiNER: {gliner_status}")
    else:
        st.error("Backend: Offline (Check FastAPI)")

    st.markdown("---")
    page = st.radio(
        "Navigation",
        [
            "Skill Extraction",
            "Resume Analysis",
            "JD Matching",
            "Candidate Ranking",
            "AI Recruiter",
        ],
        label_visibility="collapsed",
    )


# ═══════════════════════════════════════════════════════════
#                       PAGE 1 — SKILL EXTRACTION
# ═══════════════════════════════════════════════════════════

if page == "Skill Extraction":
    st.markdown('<div class="hero">Skill Extraction</div>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Extract canonical skills, technologies, and languages with spaCy + RapidFuzz + GLiNER.</p>', unsafe_allow_html=True)

    sample_skill_text = (
        "Senior ML Engineer with 5+ years building deep learning systems in Python and PyTorch. "
        "Experienced in NLP with HuggingFace Transformers, LangChain, and FastAPI. "
        "Proficient with PostgreSQL, Docker, Kubernetes, and AWS cloud infrastructure. "
        "Fluent in English and German."
    )

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        if st.button("Load Sample Text", key="btn_sample_extract"):
            st.session_state["extract_input"] = sample_skill_text

    text = st.text_area(
        "Input text (Resume excerpt or Job Description)",
        value=st.session_state.get("extract_input", ""),
        height=160,
        placeholder="Paste any text here...",
    )

    if st.button("Extract Entities", use_container_width=True):
        if not text.strip():
            st.warning("Please enter or paste text to extract.")
        else:
            with st.spinner("Extracting entities..."):
                data = safe_post("/extract", {"text": text})
            if data:
                render_profile(data, title="Extracted Profile")

                # Novel terms (GLiNER-discovered)
                novel = data.get("novel_terms", {})
                has_novel = any(novel.get(k) for k in ("skills", "technologies", "languages"))
                if has_novel:
                    st.markdown('<div class="section-header">Novel Terms Discovered (Zero-shot GLiNER)</div>', unsafe_allow_html=True)
                    nc1, nc2, nc3 = st.columns(3)
                    with nc1:
                        st.markdown(f'<div class="card"><strong style="color:#fcd34d;">Novel Skills</strong><br/>{render_tags(novel.get("skills", []), "tag-amber")}</div>', unsafe_allow_html=True)
                    with nc2:
                        st.markdown(f'<div class="card"><strong style="color:#fcd34d;">Novel Tech</strong><br/>{render_tags(novel.get("technologies", []), "tag-amber")}</div>', unsafe_allow_html=True)
                    with nc3:
                        st.markdown(f'<div class="card"><strong style="color:#fcd34d;">Novel Languages</strong><br/>{render_tags(novel.get("languages", []), "tag-amber")}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#                       PAGE 2 — RESUME ANALYSIS
# ═══════════════════════════════════════════════════════════

elif page == "Resume Analysis":
    st.markdown('<div class="hero">Resume Analysis</div>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Upload a document (.pdf, .docx, .txt) or paste resume text to profile skills and find matching roles.</p>', unsafe_allow_html=True)

    if "resume_result" not in st.session_state:
        st.session_state.resume_result = None

    tab_upload, tab_paste = st.tabs(["Upload Resume File (.pdf, .docx, .txt)", "Paste Resume Text"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Select Resume Document",
            type=["pdf", "docx", "txt"],
            help="Supports PDF documents, Microsoft Word .docx, and plain text files",
        )
        if uploaded_file is not None:
            if st.button("Analyze Uploaded File", key="btn_analyze_upload", use_container_width=True):
                with st.spinner(f"Parsing '{uploaded_file.name}' and matching roles..."):
                    res = safe_post(
                        "/upload-resume",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")},
                    )
                    if res:
                        st.session_state.resume_result = res

    with tab_paste:
        sample_resume = (
            "Alice Johnson\n"
            "Machine Learning Engineer & Data Scientist\n\n"
            "Summary: 4+ years building end-to-end NLP & computer vision pipelines.\n"
            "Skills & Technologies: Python, PyTorch, TensorFlow, Scikit-Learn, FastAPI, Docker, SQL, Git.\n"
            "Experience: Built neural search systems and deployed LLM inference microservices.\n"
            "Education: B.S. in Computer Science. Fluent in English and Spanish."
        )

        col_sample, _ = st.columns([1, 4])
        with col_sample:
            if st.button("Load Sample Resume", key="btn_sample_resume"):
                st.session_state["paste_resume_text"] = sample_resume

        resume_text_input = st.text_area(
            "Resume text",
            value=st.session_state.get("paste_resume_text", ""),
            height=180,
            placeholder="Paste candidate resume or CV text here...",
        )
        top_k = st.slider("Number of suggested roles to return", min_value=1, max_value=8, value=3)

        if st.button("Analyze Resume Text", key="btn_analyze_text", use_container_width=True):
            if not resume_text_input.strip():
                st.warning("Please enter or paste resume text.")
            else:
                with st.spinner("Analyzing candidate profile and matching taxonomy roles..."):
                    res = safe_post("/suggest-roles", {"resume_text": resume_text_input, "top_k": top_k})
                    if res:
                        st.session_state.resume_result = res

    # Display results
    data = st.session_state.resume_result
    if data:
        st.markdown("---")
        
        # Show text preview if available
        if data.get("resume_text_preview"):
            with st.expander("Extracted Resume Text Preview", expanded=False):
                st.text(data["resume_text_preview"])

        profile = data.get("candidate_profile", {})
        render_profile(profile, title="Candidate Profile")

        roles = data.get("suggested_roles", [])
        if roles:
            render_role_suggestions(roles)

        if st.button("Clear Results", key="btn_clear_resume_res"):
            st.session_state.resume_result = None
            st.rerun()


# ═══════════════════════════════════════════════════════════
#                       PAGE 3 — JD MATCHING
# ═══════════════════════════════════════════════════════════

elif page == "JD Matching":
    st.markdown('<div class="hero">JD Matching</div>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Compute detailed compatibility between a candidate resume and a specific job description.</p>', unsafe_allow_html=True)

    if "jd_match_result" not in st.session_state:
        st.session_state.jd_match_result = None

    sample_cand = (
        "Jane Doe - Senior Backend & Cloud Engineer\n"
        "Expertise in Python, FastAPI, Django, and PostgreSQL.\n"
        "Proficient in Docker, AWS (ECS, S3, RDS), Redis, CI/CD, and REST API architecture.\n"
        "Languages: English, Hindi."
    )

    sample_job = (
        "Job Title: Senior Backend Engineer (Python / Cloud)\n"
        "Requirements:\n"
        "- 4+ years Python backend development with FastAPI or Django\n"
        "- Relational databases: PostgreSQL or MySQL\n"
        "- Cloud & Containers: Docker, Kubernetes, AWS\n"
        "- Nice to have: Kafka, Redis caching, Terraform"
    )

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("Load Sample Resume", key="btn_load_jd_cand"):
            st.session_state["jd_res_text"] = sample_cand
    with col_s2:
        if st.button("Load Sample Job Description", key="btn_load_jd_job"):
            st.session_state["jd_job_text"] = sample_job

    col_l, col_r = st.columns(2)
    with col_l:
        r_text = st.text_area(
            "Candidate Resume Text",
            value=st.session_state.get("jd_res_text", ""),
            height=200,
            placeholder="Paste candidate resume text...",
        )
    with col_r:
        j_text = st.text_area(
            "Job Description Text",
            value=st.session_state.get("jd_job_text", ""),
            height=200,
            placeholder="Paste job description requirements...",
        )

    if st.button("Calculate Match Score", key="btn_run_match", use_container_width=True):
        if not r_text.strip() or not j_text.strip():
            st.warning("Please provide both resume text and job description.")
        else:
            with st.spinner("Extracting entities, calculating keyword overlap and semantic similarity..."):
                res = safe_post("/match-jd", {"resume_text": r_text, "jd_text": j_text})
                if res:
                    st.session_state.jd_match_result = res

    # Render Match Result
    match_data = st.session_state.jd_match_result
    if match_data:
        st.markdown("---")
        score = match_data.get("match_score_percent", 0.0)
        sc = score_color_class(score)
        progress_val = max(0.0, min(score / 100.0, 1.0))

        m_col1, m_col2 = st.columns([1, 2])
        with m_col1:
            tier_label = "Strong Fit" if score >= 60 else ("Moderate Fit" if score >= 35 else "Low Fit")
            st.markdown(
                f"""
                <div class="card" style="text-align:center;padding:1.8rem 1.2rem;">
                    <div style="color:#94a3b8;font-size:0.8rem;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.4rem;">Overall Match Score</div>
                    <div class="score-badge {sc}">{score}%</div>
                    <div style="font-weight:600;font-size:0.95rem;margin-top:0.4rem;color:#cbd5e1;">{tier_label}</div>
                    <div style="font-size:0.75rem;color:#64748b;margin-top:0.3rem;">70% Keyword Overlap + 30% Semantic Similarity</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(progress_val)

        with m_col2:
            matched_html = render_tags(match_data.get('matched_terms', []), 'tag-green')
            missing_html = render_tags(match_data.get('missing_terms', []), 'tag-red')
            extra_html = render_tags(match_data.get('extra_candidate_terms', []), 'tag-blue')

            st.markdown(
                f"""
                <div class="card">
                    <div class="section-header" style="margin-top:0;color:#6ee7b7;">Matched Requirements ({len(match_data.get('matched_terms', []))})</div>
                    <div style="margin-bottom:0.8rem;">{matched_html}</div>
                    <div class="section-header" style="color:#fca5a5;">Missing / Unmatched JD Terms ({len(match_data.get('missing_terms', []))})</div>
                    <div style="margin-bottom:0.8rem;">{missing_html}</div>
                    <div class="section-header" style="color:#93c5fd;">Additional Candidate Strengths ({len(match_data.get('extra_candidate_terms', []))})</div>
                    <div>{extra_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Profile Comparison
        st.markdown('<div class="section-header">Entity Breakdown Comparison</div>', unsafe_allow_html=True)
        c_prof, j_prof = st.columns(2)
        with c_prof:
            render_profile(match_data.get("candidate_profile", {}), title="Candidate Skills Extracted")
        with j_prof:
            render_profile(match_data.get("jd_profile", {}), title="JD Skills Required")


# ═══════════════════════════════════════════════════════════
#                       PAGE 4 — CANDIDATE RANKING
# ═══════════════════════════════════════════════════════════

elif page == "Candidate Ranking":
    st.markdown('<div class="hero">Candidate Ranking</div>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Compare and rank a pool of candidates against a single Job Description.</p>', unsafe_allow_html=True)

    if "candidates" not in st.session_state:
        st.session_state.candidates = {}

    col_actions, _ = st.columns([2, 3])
    with col_actions:
        if st.button("Load 3 Sample Candidates", key="btn_load_sample_pool"):
            st.session_state.candidates = {
                "Alice (Senior ML Engineer)": "Senior ML Engineer with 5+ years experience in Python, PyTorch, TensorFlow, NLP, FastAPI, Docker, and PostgreSQL.",
                "Bob (Frontend React Dev)": "Frontend Developer with 3 years building web apps using TypeScript, React, Next.js, TailwindCSS, and Node.js.",
                "Charlie (Junior Backend Dev)": "Junior Python Developer with experience in Django, basic SQL, Git, and Linux.",
            }
            st.session_state["ranking_jd"] = (
                "Senior Machine Learning Engineer needed. Must have strong Python, PyTorch, "
                "Transformers / NLP, Docker, FastAPI, and PostgreSQL database experience."
            )
            st.rerun()

    with st.expander("Add Candidate to Pool", expanded=len(st.session_state.candidates) == 0):
        c_name = st.text_input("Candidate Name / ID", key="input_cand_name", placeholder="e.g. John Smith")
        c_text = st.text_area("Candidate Resume / Profile Text", key="input_cand_text", height=100, placeholder="Paste resume...")
        if st.button("Add Candidate"):
            if c_name.strip() and c_text.strip():
                st.session_state.candidates[c_name.strip()] = c_text.strip()
                st.rerun()
            else:
                st.warning("Please provide both a candidate name and text.")

    if st.session_state.candidates:
        st.markdown(f'<div class="section-header">Candidate Pool ({len(st.session_state.candidates)} Candidates)</div>', unsafe_allow_html=True)
        for name in list(st.session_state.candidates.keys()):
            col_info, col_del = st.columns([5, 1])
            with col_info:
                char_cnt = len(st.session_state.candidates[name])
                st.markdown(
                    f'<div class="card" style="padding:0.75rem 1.2rem;margin-bottom:0.5rem;">'
                    f'<strong style="color:#c4b5fd;">{name}</strong> '
                    f'<span style="color:#64748b;font-size:0.8rem;margin-left:8px;">({char_cnt} characters)</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with col_del:
                if st.button("Remove", key=f"btn_rm_{name}"):
                    del st.session_state.candidates[name]
                    st.rerun()

        st.markdown("---")
        rank_jd = st.text_area(
            "Target Job Description",
            value=st.session_state.get("ranking_jd", ""),
            height=140,
            placeholder="Paste target job description to rank candidates against...",
        )

        if st.button("Rank All Candidates", key="btn_rank_all", use_container_width=True):
            if not rank_jd.strip():
                st.warning("Please enter a job description to rank against.")
            else:
                with st.spinner("Ranking candidates..."):
                    ranked_data = safe_post(
                        "/rank-candidates",
                        {"resumes": st.session_state.candidates, "jd_text": rank_jd},
                    )
                if ranked_data:
                    st.markdown('<div class="section-header">Leaderboard Rankings</div>', unsafe_allow_html=True)
                    for i, entry in enumerate(ranked_data, 1):
                        rank_cls = f"rank-{i}" if i <= 3 else "rank-other"
                        score = entry.get("match_score_percent", 0.0)
                        sc = score_color_class(score)
                        matched_html = render_tags(entry.get('matched_terms', []), 'tag-green')
                        missing_html = render_tags(entry.get('missing_terms', []), 'tag-red')

                        st.markdown(
                            f"""
                            <div class="card" style="display:flex;align-items:flex-start;gap:1rem;margin-bottom:0.75rem;">
                                <span class="rank-badge {rank_cls}">#{i}</span>
                                <div style="flex:1;">
                                    <div style="display:flex;justify-content:space-between;align-items:center;">
                                        <strong style="font-size:1.1rem;color:#f1f5f9;">{entry['candidate']}</strong>
                                        <span class="role-score {sc}">{score}%</span>
                                    </div>
                                    <div style="margin-top:0.4rem;">
                                        <span style="color:#94a3b8;font-size:0.82rem;font-weight:600;">Matched:</span> {matched_html}
                                    </div>
                                    <div style="margin-top:0.25rem;">
                                        <span style="color:#94a3b8;font-size:0.82rem;font-weight:600;">Missing:</span> {missing_html}
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
    else:
        st.info("No candidates added yet. Click 'Load 3 Sample Candidates' or add a candidate above.")


# ═══════════════════════════════════════════════════════════
#                       PAGE 5 — AI RECRUITER
# ═══════════════════════════════════════════════════════════

elif page == "AI Recruiter":
    st.markdown('<div class="hero">AI Recruiter</div>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Grounded Q&A and hiring recommendation powered by your local Ollama LLM (llama3:8b).</p>', unsafe_allow_html=True)

    sample_ai_cand = (
        "Sarah Lin - Data Engineer & Python Developer\n"
        "4 years experience building data pipelines with Python, PostgreSQL, Spark, and Docker.\n"
        "Strong knowledge of SQL, Airflow, and AWS S3/Redshift.\n"
        "Familiar with machine learning basics in Scikit-Learn."
    )

    sample_ai_jd = (
        "Job Title: Senior Data Engineer\n"
        "Requirements:\n"
        "- 4+ years with Python, SQL, PostgreSQL, and Apache Spark\n"
        "- Cloud data warehousing: AWS Redshift or Snowflake\n"
        "- Workflow orchestration: Apache Airflow\n"
        "- Containerization: Docker & Kubernetes"
    )

    col_ai_btn, _ = st.columns([2, 3])
    with col_ai_btn:
        if st.button("Load Sample Candidate & JD", key="btn_load_ai_sample"):
            st.session_state["ai_res_text"] = sample_ai_cand
            st.session_state["ai_jd_text"] = sample_ai_jd
            st.rerun()

    c_left, c_right = st.columns(2)
    with c_left:
        ai_res = st.text_area(
            "Candidate Resume Text",
            value=st.session_state.get("ai_res_text", ""),
            height=180,
            placeholder="Paste candidate resume...",
        )
    with c_right:
        ai_jd = st.text_area(
            "Job Description",
            value=st.session_state.get("ai_jd_text", ""),
            height=180,
            placeholder="Paste job description...",
        )

    st.markdown("---")

    # Prompt chips for quick questions
    st.markdown('<div class="section-header" style="margin-top:0;">Quick Question Templates</div>', unsafe_allow_html=True)
    q_col1, q_col2, q_col3 = st.columns(3)
    with q_col1:
        if st.button("What are candidate's top strengths?", key="q1", use_container_width=True):
            st.session_state["ai_q_input"] = "What are the candidate's top strengths for this specific role?"
    with q_col2:
        if st.button("What key skill gaps exist?", key="q2", use_container_width=True):
            st.session_state["ai_q_input"] = "What specific skills or qualifications are missing from the candidate's background?"
    with q_col3:
        if st.button("Is candidate senior-level ready?", key="q3", use_container_width=True):
            st.session_state["ai_q_input"] = "Does the candidate demonstrate sufficient seniority and hands-on depth for this position?"

    user_q = st.text_input(
        "Ask a specific question about this candidate / JD pair",
        value=st.session_state.get("ai_q_input", ""),
        placeholder="e.g. Does this candidate have adequate distributed data processing experience?",
    )

    btn_ask, btn_rec = st.columns(2)
    with btn_ask:
        ask_trigger = st.button("Ask AI Question", use_container_width=True)
    with btn_rec:
        rec_trigger = st.button("Generate Hire Recommendation", use_container_width=True)

    if ask_trigger or rec_trigger:
        if not ai_res.strip() or not ai_jd.strip():
            st.warning("Please provide both resume text and job description.")
        elif ask_trigger and not user_q.strip():
            st.warning("Please type a question or select one of the quick templates.")
        else:
            with st.spinner("Consulting local Ollama LLM with grounded RAG context..."):
                if ask_trigger:
                    resp = safe_post("/ask", {"resume_text": ai_res, "jd_text": ai_jd, "question": user_q})
                else:
                    resp = safe_post("/recommend", {"resume_text": ai_res, "jd_text": ai_jd})

            if resp:
                st.markdown('<div class="section-header">Query / Task</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="card" style="color:#c4b5fd;font-weight:600;">{resp.get("question", "Hire Recommendation")}</div>', unsafe_allow_html=True)

                st.markdown('<div class="section-header">LLM Response (llama3:8b)</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="llm-answer">{resp.get("answer", "No response generated.")}</div>', unsafe_allow_html=True)

                # Grounding Match Summary
                ms = resp.get("match_summary", {})
                if ms:
                    score = ms.get("match_score_percent", 0.0)
                    sc = score_color_class(score)
                    matched_html = render_tags(ms.get('matched_terms', []), 'tag-green')
                    missing_html = render_tags(ms.get('missing_terms', []), 'tag-red')

                    st.markdown('<div class="section-header">RAG Grounding Summary</div>', unsafe_allow_html=True)
                    st.markdown(
                        f"""
                        <div class="card">
                            <div style="margin-bottom:0.5rem;">
                                <span style="color:#94a3b8;font-size:0.9rem;">Compatibility Score:</span>
                                <span class="role-score {sc}" style="font-size:1.15rem;margin-left:8px;">{score}%</span>
                            </div>
                            <div style="margin-bottom:0.35rem;">
                                <span style="color:#94a3b8;font-size:0.83rem;font-weight:600;">Matched Terms:</span> {matched_html}
                            </div>
                            <div>
                                <span style="color:#94a3b8;font-size:0.83rem;font-weight:600;">Missing Terms:</span> {missing_html}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
