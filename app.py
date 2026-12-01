import os
import io
import time
import shutil
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import project pipeline modules
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

# PDF generation imports
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable

# ─────────────────────────────────────────────────────────────────────────────
# 1. STREAMLIT PAGE CONFIGURATION & CUSTOM THEME INJECTION
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Video Assistant & Meeting Intelligence",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished alignment, spacing, typography, and card design
st.markdown("""
<style>
    /* Global Container Spacing */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        max-width: 1400px;
    }

    /* Gradient Header Styling */
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 50%, #0369A1 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.2);
    }
    .main-header h1 {
        color: #FFFFFF !important;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        margin-bottom: 0.3rem !important;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .main-header p {
        color: #E2E8F0 !important;
        font-size: 1.05rem !important;
        margin-bottom: 0 !important;
        opacity: 0.95;
    }

    /* Metric & KPI Cards */
    .metric-card {
        background: var(--secondary-background-color, rgba(255, 255, 255, 0.05)) !important;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        transition: transform 0.15s ease-in-out, box-shadow 0.15s ease-in-out;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.08);
    }
    .metric-title {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #94A3B8 !important;
        letter-spacing: 0.5px;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: var(--text-color, #F1F5F9) !important;
    }

    /* Card Containers */
    .content-card {
        background: var(--secondary-background-color, rgba(255, 255, 255, 0.05)) !important;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        border-radius: 12px;
        padding: 1.4rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 5px rgba(0,0,0,0.03);
    }
    .content-card h4 {
        color: var(--text-color, #F1F5F9) !important;
    }
    .content-card p {
        color: #94A3B8 !important;
    }
    .content-card-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--text-color, #38BDF8) !important;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        padding-bottom: 0.5rem;
    }

    /* Badge Pills */
    .badge-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-blue { background: rgba(59, 130, 246, 0.2); color: #60A5FA; }
    .badge-green { background: rgba(16, 185, 129, 0.2); color: #34D399; }
    .badge-amber { background: rgba(245, 158, 11, 0.2); color: #FBBF24; }
    .badge-purple { background: rgba(168, 85, 247, 0.2); color: #C084FC; }

    /* Action Item & Decision Item Styling (Dark & Light Theme Adaptive) */
    .item-box {
        background: rgba(59, 130, 246, 0.1) !important;
        border: 1px solid rgba(59, 130, 246, 0.25) !important;
        border-left: 5px solid #3B82F6 !important;
        border-radius: 6px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        font-size: 0.95rem;
        line-height: 1.5;
        color: var(--text-color, #F1F5F9) !important;
    }
    .item-box b {
        color: #60A5FA !important;
    }
    .item-box-green {
        background: rgba(16, 185, 129, 0.12) !important;
        border: 1px solid rgba(16, 185, 129, 0.3) !important;
        border-left: 5px solid #10B981 !important;
        color: var(--text-color, #F1F5F9) !important;
    }
    .item-box-green b {
        color: #34D399 !important;
    }
    .item-box-amber {
        background: rgba(245, 158, 11, 0.12) !important;
        border: 1px solid rgba(245, 158, 11, 0.3) !important;
        border-left: 5px solid #F59E0B !important;
        color: var(--text-color, #F1F5F9) !important;
    }
    .item-box-amber b {
        color: #FBBF24 !important;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid rgba(148, 163, 184, 0.2);
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        border-radius: 8px 8px 0 0;
        padding: 0 18px;
        font-weight: 600;
        font-size: 0.95rem;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        color: #38BDF8 !important;
        border-bottom: 3px solid #38BDF8 !important;
        background-color: transparent !important;
    }

    /* Quick Question Prompt Chips */
    .chip-btn {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        color: #1E40AF;
        padding: 0.35rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        margin: 0.2rem;
        display: inline-block;
        cursor: pointer;
    }

    /* Custom Scrollbar for Transcript */
    .transcript-box {
        background: var(--secondary-background-color, rgba(255, 255, 255, 0.05)) !important;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        border-radius: 10px;
        padding: 1.2rem;
        height: 420px;
        overflow-y: auto;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 0.95rem;
        line-height: 1.7;
        color: var(--text-color, #F1F5F9) !important;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. SESSION STATE INITIALIZATION
# ─────────────────────────────────────────────────────────────────────────────
if "processed" not in st.session_state:
    st.session_state.processed = False
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "source_type" not in st.session_state:
    st.session_state.source_type = "YouTube URL"
if "current_source_name" not in st.session_state:
    st.session_state.current_source_name = ""


# ─────────────────────────────────────────────────────────────────────────────
# 3. HELPER FUNCTIONS: PDF GENERATION & PARSING
# ─────────────────────────────────────────────────────────────────────────────
def generate_minutes_pdf(result: dict) -> bytes:
    """Generates an executive Meeting Minutes PDF summary on the fly."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=45,
        rightMargin=45,
        topMargin=45,
        bottomMargin=45
    )
    
    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        parent=base_styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1E3A8A")
    )
    h2_style = ParagraphStyle(
        'H2',
        parent=base_styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0284C7"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )
    body_style = ParagraphStyle(
        'Body',
        parent=base_styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4
    )

    story = []
    # Title & Metadata
    meeting_title = result.get("title", "Meeting Executive Summary")
    story.append(Paragraph(f"<b>{meeting_title}</b>", title_style))
    story.append(Spacer(1, 4))
    
    timestamp = datetime.now().strftime("%B %d, %Y - %I:%M %p")
    story.append(Paragraph(f"<i>Generated by AI Video Assistant on {timestamp}</i>", body_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1E3A8A"), spaceBefore=4, spaceAfter=8))
    
    # Executive Summary
    story.append(Paragraph("<b>Executive Summary</b>", h2_style))
    summary_text = result.get("summary", "No summary available.").replace("\n", "<br/>")
    story.append(Paragraph(summary_text, body_style))
    story.append(Spacer(1, 6))

    # Action Items
    story.append(Paragraph("<b>Action Items &amp; Deliverables</b>", h2_style))
    action_text = result.get("action_items", "No action items recorded.").replace("\n", "<br/>")
    story.append(Paragraph(action_text, body_style))
    story.append(Spacer(1, 6))

    # Key Decisions
    story.append(Paragraph("<b>Key Decisions Made</b>", h2_style))
    decision_text = result.get("key_decisions", "No key decisions recorded.").replace("\n", "<br/>")
    story.append(Paragraph(decision_text, body_style))
    story.append(Spacer(1, 6))

    # Open Questions
    story.append(Paragraph("<b>Open Questions &amp; Next Steps</b>", h2_style))
    questions_text = result.get("open_questions", "None recorded.").replace("\n", "<br/>")
    story.append(Paragraph(questions_text, body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def parse_list_items(text: str) -> list:
    """Parses numbered or bulleted markdown text into clean individual strings.
    Returns empty list if no valid items or negative response from LLM."""
    if not text or not text.strip():
        return []

    text_clean = text.strip()
    lower = text_clean.lower()

    # Known negative empty responses from LLMs
    negatives = [
        "no key decisions found",
        "no action items found",
        "no open questions found",
        "no decisions found",
        "no action items",
        "none found",
        "none.",
        "none",
        "n/a",
        "no specific action items",
        "no specific decisions",
    ]
    if any(lower == neg or lower.startswith(neg) for neg in negatives):
        return []

    lines = text_clean.split("\n")
    cleaned = []
    current_item = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Ignore introductory header lines like "Here are the action items:"
        if stripped.lower().endswith(":") and not any(char.isdigit() for char in stripped[:3]) and len(stripped.split()) < 8:
            continue

        # Check if line begins a new item (1., 2., -, *, etc.)
        is_new_item = False
        if stripped[0].isdigit() and ("." in stripped[:5] or ")" in stripped[:5]):
            is_new_item = True
        elif stripped.startswith(("- ", "* ", "• ", "+ ")):
            if not line.startswith(("   ", "\t")):
                is_new_item = True

        if is_new_item:
            if current_item:
                item_text = "<br/>".join(current_item).strip()
                if item_text and not any(neg in item_text.lower() for neg in ["no action items", "no key decisions"]):
                    cleaned.append(item_text)
                current_item = []
            content = stripped.lstrip("0123456789.-*•+) ")
            current_item.append(content)
        else:
            current_item.append(stripped)

    if current_item:
        item_text = "<br/>".join(current_item).strip()
        if item_text and not any(neg in item_text.lower() for neg in ["no action items", "no key decisions"]):
            cleaned.append(item_text)

    # Fallback to paragraph chunks if standard list markers weren't used
    if not cleaned and len(text_clean) > 5 and not any(neg in lower for neg in negatives):
        paras = [p.strip() for p in text_clean.split("\n\n") if p.strip()]
        cleaned = [p for p in paras if not any(neg in p.lower() for neg in negatives)]

    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# 4. SIDEBAR CONTROLS & ENVIRONMENT STATUS
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎙️ AI Video Assistant")
    st.caption("Multimodal Video & Meeting Intelligence Engine")
    st.markdown("---")

    # API Status Check
    mistral_key = os.getenv("MISTRAL_API_KEY")
    sarvam_key = os.getenv("SARVAM_API_KEY")
    
    with st.expander("🔑 API Key Status", expanded=False):
        if mistral_key:
            st.success("✅ Mistral AI Key: Active", icon="🟢")
        else:
            st.error("❌ Mistral AI Key: Missing (.env)", icon="🔴")
            
        if sarvam_key:
            st.success("✅ Sarvam AI Key: Active", icon="🟢")
        else:
            st.warning("⚠️ Sarvam Key: Missing (Hinglish mode disabled)", icon="🟡")

    st.markdown("#### 1. Input Source")
    input_source = st.radio(
        "Choose media input type:",
        ["YouTube Video URL", "Local Video / Audio File"],
        index=0,
        label_visibility="collapsed"
    )

    youtube_url = ""
    uploaded_file = None

    if input_source == "YouTube Video URL":
        youtube_url = st.text_input(
            "Paste YouTube Video Link:",
            placeholder="https://www.youtube.com/watch?v=...",
            help="Supports standard YouTube videos, Shorts, and unlisted links."
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload Recording:",
            type=["mp4", "mkv", "mov", "avi", "wav", "mp3", "m4a"],
            help="Upload meeting MP4, video lecture, or podcast audio."
        )

    st.markdown("#### 2. Spoken Language")
    language_choice = st.selectbox(
        "Audio Language Engine:",
        ["English (OpenAI Whisper)", "Hinglish / Hindi (Sarvam AI Translate)"],
        index=0,
        help="Select Hinglish if participants mix Hindi and English. Sarvam translates it to fluent English."
    )
    lang_param = "hinglish" if "Hinglish" in language_choice else "english"

    st.markdown("---")

    # Run Analysis Button
    run_btn = st.button("🚀 Analyze Video & Meeting", type="primary", use_container_width=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.caption("Built with LangChain LCEL, Whisper, Sarvam AI, Mistral-Small, & ChromaDB.")


# ─────────────────────────────────────────────────────────────────────────────
# 5. PIPELINE EXECUTION ENGINE WITH VISUAL STEP-BY-STEP PROGRESS
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    source_to_process = None
    display_name = ""

    if input_source == "YouTube Video URL":
        if not youtube_url.strip():
            st.warning("⚠️ Please enter a valid YouTube URL first.")
        else:
            source_to_process = youtube_url.strip()
            display_name = youtube_url.strip()
    else:
        if uploaded_file is None:
            st.warning("⚠️ Please upload a media file first.")
        else:
            os.makedirs("downloads", exist_ok=True)
            temp_path = os.path.join("downloads", uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            source_to_process = temp_path
            display_name = uploaded_file.name

    if source_to_process:
        if lang_param == "hinglish" and not sarvam_key:
            st.error("❌ Sarvam API Key is required for Hinglish transcription. Please add SARVAM_API_KEY to your `.env` file.")
        elif not mistral_key:
            st.error("❌ Mistral API Key is required for summarization & RAG. Please add MISTRAL_API_KEY to your `.env` file.")
        else:
            # Multi-step progress container
            with st.status("🎬 Processing Media & Generating Meeting Intelligence...", expanded=True) as status_box:
                try:
                    # Step 1: Media Ingestion & Chunking
                    status_box.update(label="📥 [Step 1/5] Extracting audio stream and standardizing to 16kHz Mono WAV...", state="running")
                    st.write("• Normalizing audio container and creating 10-minute sliding chunks...")
                    chunks = process_input(source_to_process)
                    st.write(f"  ✓ Created {len(chunks)} audio chunk(s) for deep-learning transcription.")

                    # Step 2: Speech-to-Text Transcription
                    stt_engine_name = "Sarvam AI saaras:v2.5 (Indic Translate)" if lang_param == "hinglish" else "OpenAI Whisper (Local Base)"
                    status_box.update(label=f"🎙️ [Step 2/5] Transcribing speech via {stt_engine_name}...", state="running")
                    st.write(f"• Executing Speech-to-Text inference ({lang_param.capitalize()} mode)...")
                    transcript = transcribe_all(chunks, language=lang_param)
                    st.write(f"  ✓ Transcription complete ({len(transcript.split())} words generated).")

                    # Step 3: Title & Map-Reduce Summarization
                    status_box.update(label="🧠 [Step 3/5] Running Map-Reduce Summarization via Mistral AI...", state="running")
                    st.write("• Slicing transcript into 3,000-char blocks & executing Map chains...")
                    title = generate_title(transcript)
                    summary = summarize(transcript)
                    st.write("  ✓ Synthesized executive meeting summary.")

                    # Step 4: Structured Deliverables Extraction
                    status_box.update(label="📋 [Step 4/5] Extracting Action Items, Key Decisions & Questions...", state="running")
                    st.write("• Extracting assigned action items (owner + deadline)...")
                    action_items = extract_action_items(transcript)
                    st.write("• Extracting strategic key decisions...")
                    decisions = extract_key_decisions(transcript)
                    st.write("• Extracting open questions & follow-ups...")
                    questions = extract_questions(transcript)
                    st.write("  ✓ Structured deliverables extracted successfully.")

                    # Step 5: Vector Indexing & RAG Chain Construction
                    status_box.update(label="⚡ [Step 5/5] Building ChromaDB Vector Index & Grounded RAG Chain...", state="running")
                    st.write("• Generating 384-dimensional dense embeddings with all-MiniLM-L6-v2...")
                    st.write("• Indexing chunks into ChromaDB persistent collection...")
                    rag_chain = build_rag_chain(transcript)
                    st.write("  ✓ Grounded RAG chain primed for conversational Q&A.")

                    # Save results in session state
                    st.session_state.pipeline_result = {
                        "title": title,
                        "transcript": transcript,
                        "summary": summary,
                        "action_items": action_items,
                        "key_decisions": decisions,
                        "open_questions": questions,
                        "rag_chain": rag_chain,
                        "chunks_count": len(chunks),
                        "word_count": len(transcript.split()),
                        "language": lang_param,
                        "source_name": display_name,
                    }
                    st.session_state.processed = True
                    st.session_state.chat_history = []
                    st.session_state.current_source_name = display_name
                    
                    status_box.update(label="🎉 Processing Complete! Meeting Brain Ready.", state="complete", expanded=False)
                    st.toast("Meeting analyzed successfully!", icon="✅")

                except Exception as e:
                    status_box.update(label="❌ Pipeline execution failed", state="error")
                    st.error(f"Error occurred during execution: {str(e)}")
                    st.exception(e)


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN CONTENT VISUALIZATION DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

# Hero Header Block
st.markdown("""
<div class="main-header">
    <h1>🎙️ AI Video Assistant & Meeting Intelligence</h1>
    <p>Automated Dual-Engine Speech Recognition (Whisper + Sarvam AI) • Map-Reduce Summarization • Grounded RAG Copilot</p>
</div>
""", unsafe_allow_html=True)

# If no data has been analyzed yet, show welcome instructions & media preview
if not st.session_state.processed:
    col_intro, col_preview = st.columns([1.1, 0.9], gap="large")
    
    with col_intro:
        st.markdown("### 🌟 Welcome to Your Video AI Copilot")
        st.markdown("""
        Transform long, unsearchable videos and recorded meetings into **actionable executive intelligence**:
        
        1. **Paste a YouTube URL** or **Upload a local recording** (.mp4, .mkv, .wav, .mp3) in the left sidebar.
        2. **Select your spoken language**:
           - **English**: Processed locally via OpenAI Whisper.
           - **Hinglish**: Powered by Sarvam AI `saaras:v2.5` to transcribe and translate Indian code-switching.
        3. **Click 'Analyze Video & Meeting'** to generate:
           - 📑 **Hierarchical Map-Reduce Executive Summary**
           - ✅ **Action Items** with Owners and Deadlines
           - 🔑 **Key Strategic Decisions**
           - ❓ **Unresolved / Open Questions**
           - 💬 **Interactive Chat Copilot** (Talk directly with your video!)
        """)

        st.info("💡 **Pro-Tip**: You can also ask specific questions about decisions or deadlines in the **'Chat with Meeting'** tab once analyzed.", icon="💡")

    with col_preview:
        st.markdown("### 📺 Media Ingestion Preview")
        if input_source == "YouTube Video URL" and youtube_url.strip():
            try:
                st.video(youtube_url.strip())
            except Exception:
                st.info("Enter a valid YouTube link in the sidebar to preview video here.")
        elif input_source == "Local Video / Audio File" and uploaded_file is not None:
            if uploaded_file.name.lower().endswith((".mp4", ".mov", ".mkv")):
                st.video(uploaded_file)
            else:
                st.audio(uploaded_file)
        else:
            st.markdown("""
            <div style="background: #F8FAFC; border: 2px dashed #CBD5E1; border-radius: 12px; padding: 3rem 1rem; text-align: center; color: #64748B;">
                <p style="font-size: 2rem; margin-bottom: 0.5rem;">📹</p>
                <b>No media loaded yet</b><br/>
                Provide a YouTube link or file in the sidebar to preview and process.
            </div>
            """, unsafe_allow_html=True)

else:
    # ── Display Analyzed Results ──────────────────────────────────────────────
    result = st.session_state.pipeline_result

    # Top Executive Bar: Meeting Title & Action Buttons
    col_t1, col_t2 = st.columns([3, 1], gap="medium")
    with col_t1:
        st.markdown(f"## 📌 {result['title']}")
        st.markdown(f"**Source:** `{result['source_name']}` &nbsp;|&nbsp; **Language Mode:** `{result['language'].upper()}`")
    with col_t2:
        # Generate PDF bytes for download
        pdf_bytes = generate_minutes_pdf(result)
        st.download_button(
            label="📄 Export PDF Report",
            data=pdf_bytes,
            file_name=f"Meeting_Minutes_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    # Metric KPI Highlights
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Speech Engine</div>
            <div class="metric-value">{"Sarvam AI" if result['language'] == 'hinglish' else "Whisper"}</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Transcript Length</div>
            <div class="metric-value">{result['word_count']:,} <span style="font-size: 0.8rem; font-weight: 500;">words</span></div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        action_count = len(parse_list_items(result['action_items']))
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Action Items</div>
            <div class="metric-value">{action_count} <span style="font-size: 0.8rem; font-weight: 500;">tasks</span></div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        decision_count = len(parse_list_items(result['key_decisions']))
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Key Decisions</div>
            <div class="metric-value">{decision_count} <span style="font-size: 0.8rem; font-weight: 500;">logged</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    # ── Interactive Tabbed Content Dashboard ───────────────────────────────────
    tabs = st.tabs([
        "📑 Executive Summary",
        "✅ Action Items",
        "🔑 Key Decisions",
        "❓ Open Questions",
        "💬 Chat with Meeting (RAG)",
        "📜 Full Transcript",
        "📥 Export Center"
    ])

    # TAB 1: EXECUTIVE SUMMARY
    with tabs[0]:
        st.markdown("### 📋 Executive Meeting Summary")
        st.markdown("""
        <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); border-left: 5px solid #10B981; padding: 0.8rem 1rem; border-radius: 6px; margin-bottom: 1rem; font-size: 0.9rem; color: var(--text-color, #F1F5F9);">
            <b style="color: #34D399;">Map-Reduce Synthesis:</b> Synthesized from multi-stage chunk analysis using Mistral-Small to prevent context degradation.
        </div>
        """, unsafe_allow_html=True)
        st.markdown(result['summary'])

    # TAB 2: ACTION ITEMS
    with tabs[1]:
        st.markdown("### ✅ Action Items & Deliverables")
        st.caption("Extracted with dedicated single-responsibility zero-shot chain (Task, Owner, Deadline).")
        
        parsed_actions = parse_list_items(result['action_items'])
        if parsed_actions:
            for idx, item in enumerate(parsed_actions, start=1):
                col_check, col_text = st.columns([0.06, 0.94])
                with col_check:
                    st.checkbox("", key=f"action_chk_{idx}", label_visibility="collapsed")
                with col_text:
                    st.markdown(f"""
                    <div class="item-box">
                        <b style="color: #60A5FA;">Task #{idx}:</b> <span style="color: var(--text-color, #F1F5F9);">{item}</span>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No actionable tasks identified in this recording.")

    # TAB 3: KEY DECISIONS
    with tabs[2]:
        st.markdown("### 🔑 Key Strategic Decisions")
        st.caption("Agreed milestones, technical decisions, and strategic consensus.")
        
        parsed_decisions = parse_list_items(result['key_decisions'])
        if parsed_decisions:
            for idx, item in enumerate(parsed_decisions, start=1):
                st.markdown(f"""
                <div class="item-box item-box-green">
                    <b style="color: #34D399;">Decision #{idx}:</b> <span style="color: var(--text-color, #F1F5F9);">{item}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No explicit binding decisions detected.")

    # TAB 4: OPEN QUESTIONS
    with tabs[3]:
        st.markdown("### ❓ Open Questions & Unresolved Topics")
        st.caption("Questions raised during the session that require follow-up investigation.")
        
        parsed_questions = parse_list_items(result['open_questions'])
        if parsed_questions:
            for idx, item in enumerate(parsed_questions, start=1):
                st.markdown(f"""
                <div class="item-box item-box-amber">
                    <b style="color: #FBBF24;">Open Item #{idx}:</b> <span style="color: var(--text-color, #F1F5F9);">{item}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("All items were resolved; no open questions recorded.")

    # TAB 5: INTERACTIVE RAG CHAT (CHAT WITH YOUR MEETING)
    with tabs[4]:
        st.markdown("### 💬 Chat with Your Meeting (Grounded RAG)")
        st.caption("Ask questions about discussions, specific quotes, or decisions. Responses are grounded strictly on the transcript via ChromaDB semantic search.")

        # Starter Chips (Quick prompt suggestions)
        st.markdown("**Quick Prompts:**")
        chip_col1, chip_col2, chip_col3, chip_col4 = st.columns(4)
        quick_prompt = None
        if chip_col1.button("📌 What were the key deadlines?", use_container_width=True):
            quick_prompt = "What were the key deadlines mentioned in this meeting?"
        if chip_col2.button("👤 Who was assigned tasks?", use_container_width=True):
            quick_prompt = "Who was assigned responsibilities and tasks?"
        if chip_col3.button("⚠️ Any blockers or risks?", use_container_width=True):
            quick_prompt = "Were there any blockers, risks, or concerns discussed?"
        if chip_col4.button("🎯 Next major milestone?", use_container_width=True):
            quick_prompt = "What is the next major milestone or deliverable?"

        # Display Chat History
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        # Chat Input Bar
        user_query = st.chat_input("Ask anything about this meeting...")
        prompt_to_run = quick_prompt or user_query

        if prompt_to_run:
            # Display user message
            st.session_state.chat_history.append({"role": "user", "content": prompt_to_run})
            with st.chat_message("user"):
                st.markdown(prompt_to_run)

            # Generate RAG response
            with st.chat_message("assistant"):
                with st.spinner("Searching transcript context in ChromaDB..."):
                    rag_engine = result["rag_chain"]
                    answer = ask_question(rag_engine, prompt_to_run)
                    st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    # TAB 6: FULL TRANSCRIPT
    with tabs[5]:
        st.markdown("### 📜 Full Normalized Transcript")
        col_search, col_stats = st.columns([2, 1])
        with col_search:
            search_query = st.text_input("🔍 Search transcript for keyword:", placeholder="Filter by keyword (e.g. database, deadline, client)...")
        with col_stats:
            st.markdown(f"<p style='margin-top: 1.8rem; font-size: 0.9rem; color: #64748B;'>Total Words: <b>{result['word_count']:,}</b></p>", unsafe_allow_html=True)

        transcript_text = result["transcript"]
        if search_query:
            highlighted = transcript_text.replace(search_query, f"<mark style='background-color: #FDE047; color: #0F172A; font-weight: 600; padding: 2px 5px; border-radius: 3px;'>{search_query}</mark>")
            st.markdown(f"<div class='transcript-box'>{highlighted}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='transcript-box'>{transcript_text}</div>", unsafe_allow_html=True)

    # TAB 7: EXPORT CENTER
    with tabs[6]:
        st.markdown("### 📥 Meeting Documentation & Export Center")
        st.caption("Download your meeting intelligence in multiple standard formats.")

        exp_col1, exp_col2, exp_col3 = st.columns(3, gap="medium")
        
        with exp_col1:
            st.markdown("""
            <div class="content-card" style="text-align: center;">
                <p style="font-size: 2.2rem; margin-bottom: 0.5rem;">📄</p>
                <h4>Formal PDF Report</h4>
                <p style="font-size: 0.85rem; color: #64748B;">Executive meeting minutes formatted with styling, tables, and branding.</p>
            </div>
            """, unsafe_allow_html=True)
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=f"{result['title'].replace(' ', '_')}_Minutes.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        with exp_col2:
            st.markdown("""
            <div class="content-card" style="text-align: center;">
                <p style="font-size: 2.2rem; margin-bottom: 0.5rem;">📝</p>
                <h4>Markdown Notes (.md)</h4>
                <p style="font-size: 0.85rem; color: #64748B;">Ready to import into Notion, Obsidian, GitHub, or documentation wikis.</p>
            </div>
            """, unsafe_allow_html=True)
            md_content = f"""# {result['title']}
*Source: {result['source_name']} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*

## Executive Summary
{result['summary']}

## Action Items
{result['action_items']}

## Key Decisions
{result['key_decisions']}

## Open Questions
{result['open_questions']}

## Full Transcript
{result['transcript']}
"""
            st.download_button(
                label="Download Markdown (.md)",
                data=md_content,
                file_name=f"{result['title'].replace(' ', '_')}.md",
                mime="text/markdown",
                use_container_width=True
            )

        with exp_col3:
            st.markdown("""
            <div class="content-card" style="text-align: center;">
                <p style="font-size: 2.2rem; margin-bottom: 0.5rem;">📜</p>
                <h4>Plain Transcript (.txt)</h4>
                <p style="font-size: 0.85rem; color: #64748B;">Raw verbatim text transcript of the entire recording.</p>
            </div>
            """, unsafe_allow_html=True)
            st.download_button(
                label="Download Transcript (.txt)",
                data=result['transcript'],
                file_name=f"{result['title'].replace(' ', '_')}_Transcript.txt",
                mime="text/plain",
                use_container_width=True
            )
