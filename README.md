<div align="center">

# 🎙️ AI Video Assistant & Meeting Intelligence

### End-to-End Multimodal Video Ingestion • Dual-Engine Speech Recognition (Whisper + Sarvam AI) • Map-Reduce Summarization • Grounded RAG Copilot

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain LCEL](https://img.shields.io/badge/LangChain-LCEL-orange.svg?logo=chainlink&logoColor=white)](https://python.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-red.svg)](https://www.trychroma.com/)
[![OpenAI Whisper](https://img.shields.io/badge/OpenAI-Whisper-black.svg?logo=openai&logoColor=white)](https://github.com/openai/whisper)
[![Google Gemini](https://img.shields.io/badge/Google-Gemini-4285F4.svg?logo=google&logoColor=white)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Architecture](#-system-architecture) • [Features](#-key-features) • [Quickstart](#-quickstart--installation) • [Usage](#-usage) • [Tech Stack](#-technology-stack)

</div>

---

## 📖 Overview

The **AI Video Assistant & Meeting Intelligence System** transforms unstructured, long-form video recordings (YouTube lectures, Zoom/Teams calls, podcasts, and local MP4/MKV files) into structured, actionable executive intelligence.

### 🚩 Key Problems Solved:
1. **The Video Black-Box:** Scrubbing through 60-minute video recordings is a tedious, time-consuming review bottleneck.
2. **Lost Commitments & Accountability:** Over 70% of verbal action items, tasks, and deadlines are forgotten due to incomplete manual note-taking.
3. **The Indian Code-Switching Barrier ("Hinglish"):** Western ASR models produce phonetic nonsense on mixed Hindi-English speech. This project integrates **Sarvam AI** with a 25-second micro-slicing buffer to transcribe and translate Hinglish into coherent English.
4. **Context Window Limits & "Lost in the Middle":** A 90-minute transcript exceeds standard prompt context limits. We use **Map-Reduce summarization** to synthesize long transcripts hierarchically.
5. **Zero-Hallucination Q&A:** A grounded **RAG pipeline** built with **ChromaDB** and `all-MiniLM-L6-v2` embeddings ensures users can chat directly with their video without hallucinations.

---

## ⚡ Key Features

- **🎬 Universal Media Ingestion:** Ingests live YouTube URLs (with automatic anti-bot client bypass & browser cookie authentication) and local media files (`.mp4`, `.mkv`, `.mov`, `.wav`, `.mp3`).
- **🎙️ Dual-Engine Multilingual Speech-to-Text:**
  - **OpenAI Whisper (Local Base):** Free, private, on-device CPU transcription for English.
  - **Sarvam AI (`saaras:v2.5`):** Specialized Indic foundation model translating code-switched Hinglish into English with automatic 25s micro-slicing.
- **🧠 Map-Reduce Hierarchical Summarizer:** Splits long transcripts into 3,000-character segments, generates chunk-level summaries, and synthesizes them into an executive summary with bullet points.
- **✅ Automated Deliverable Extraction:**
  - **Action Items:** Task description, assigned owner/team, and deadlines.
  - **Key Decisions:** Strategic choices, technical decisions, and underlying rationale.
  - **Open Questions:** Unresolved dilemmas and follow-ups.
- **💬 Grounded RAG Meeting Copilot:** Chat interactively with the meeting transcript using semantic search in ChromaDB (`k=4`) with strict anti-hallucination negative constraints.
- **🎨 Interactive Streamlit UI:** Modern dashboard with light/dark theme adaptation, media preview player, real-time multi-step progress tracking, and transcript keyword search.
- **📄 One-Click Export Center:** Export meeting intelligence into formatted **Executive PDF reports**, **Markdown notes (`.md`)**, or raw text.

---

## 🏗️ System Architecture

```
   [ YouTube URL or Local File (.mp4/.mkv/.wav) ]
                         │
                         ▼
  [ utils/audio_processor.py: yt-dlp + FFmpeg + Pydub ]
       (Standardizes to 16kHz Mono WAV & 10-min Chunks)
                         │
                         ▼
        [ core/transcriber.py: Dynamic STT Router ]
       ┌─────────────────┴─────────────────┐
  (If English)                        (If Hinglish)
       ▼                                   ▼
 [ OpenAI Whisper ]             [ Sarvam AI saaras:v2.5 ]
  (Runs on CPU)                 (25s Micro-slicing buffer)
       └─────────────────┬─────────────────┘
                         ▼
               [ Full Clean Transcript ]
       ┌─────────────────┼─────────────────┐
       ▼                 ▼                 ▼
[ core/summarizer.py ] [ core/extractor.py ] [ core/vector_store.py ]
• Title Chain          • Action Items        • Chunking (500 chars)
• Map-Reduce Summary     (Owner, Deadline)   • all-MiniLM-L6-v2 Embeddings
                       • Key Decisions       • ChromaDB Collection
                       • Open Questions                    │
                                                           ▼
                                                [ core/rag_engine.py ]
                                                • Grounded LCEL RAG Chain
                                                • Interactive Terminal / UI Q&A
```

---

## 📂 Project Structure

```text
AI VIDEO ASSISTANT/
├── app.py                      # Interactive Streamlit Web UI Dashboard
├── main.py                     # CLI pipeline runner & interactive terminal chat
├── requirements.txt            # Project dependencies
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules for keys, heavy media, and local artifacts
├── core/
│   ├── transcriber.py          # Dual-engine STT router (Whisper + Sarvam AI)
│   ├── summarizer.py           # Map-Reduce summarization & title generation
│   ├── extractor.py            # High-recall Action Items & Decisions extractors
│   ├── vector_store.py         # ChromaDB indexing & all-MiniLM-L6-v2 embeddings
│   └── rag_engine.py           # Grounded LCEL RAG conversational chain
└── utils/
    └── audio_processor.py      # Media ingestion, FFmpeg normalization & chunking
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yash5556-1k125/AI-Video-Assistant-Meeting-Intelligence-System.git
cd AI-Video-Assistant-Meeting-Intelligence-System
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note on FFmpeg:** FFmpeg is required for audio extraction. On Windows, install via `winget install Gyan.FFmpeg`. On macOS, use `brew install ffmpeg`. On Ubuntu/Debian, use `sudo apt install ffmpeg`.

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and insert your API keys:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
MISTRAL_API_KEY=your_mistral_api_key_here
SARVAM_API_KEY=your_sarvam_api_key_here # Required for Hinglish speech
```

---

## 💻 Usage

### Run the Interactive Streamlit Web UI
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser to paste video links, upload recordings, view decisions, and chat with your meeting!

### Run via Command-Line Interface (CLI)
```bash
python main.py
```

---

## 🛠️ Technology Stack

| Layer | Technologies | Role in System |
| :--- | :--- | :--- |
| **Media & Audio Ingestion** | `yt-dlp`, `FFmpeg`, `Pydub` | Multi-strategy stream download, 16kHz mono normalization, 10-minute sliding chunking |
| **Speech-to-Text (ASR)** | `OpenAI Whisper`, `Sarvam AI` | Dual-engine routing: Local Whisper for English; Sarvam `saaras:v2.5` for Hinglish |
| **Orchestration** | `LangChain LCEL` | Declarative runnable pipelines with streaming and error handling |
| **Reasoning LLMs** | `Google Gemini`, `Mistral AI` | High-recall fact extraction and Map-Reduce synthesis |
| **Embeddings & Vector Store** | `all-MiniLM-L6-v2`, `ChromaDB` | 384-dimensional dense semantic vectors, sub-second cosine similarity search |
| **UI & Visualization** | `Streamlit`, `ReportLab` | Reactive web interface and automatic on-the-fly PDF report generation |

---

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
