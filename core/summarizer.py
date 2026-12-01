import os
import time
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PRIMARY_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_GEMINI_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash")
MAP_CHUNK_SIZE = int(os.getenv("SUMMARY_CHUNK_SIZE", "8000"))
MAP_CHUNK_OVERLAP = int(os.getenv("SUMMARY_CHUNK_OVERLAP", "400"))
CHUNK_DELAY_SECONDS = float(os.getenv("GEMINI_CHUNK_DELAY", "0.5"))


def get_llm(temperature: float = 0.3):
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment / .env")

    primary_llm = ChatGoogleGenerativeAI(
        model=PRIMARY_GEMINI_MODEL,
        api_key=api_key,
        temperature=temperature,
        max_retries=5,
    )

    if FALLBACK_GEMINI_MODEL and FALLBACK_GEMINI_MODEL != PRIMARY_GEMINI_MODEL:
        fallback_llm = ChatGoogleGenerativeAI(
            model=FALLBACK_GEMINI_MODEL,
            api_key=api_key,
            temperature=temperature,
            max_retries=3,
        )
        return primary_llm.with_fallbacks([fallback_llm])

    return primary_llm


def split_transcript(transcript: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAP_CHUNK_SIZE,
        chunk_overlap=MAP_CHUNK_OVERLAP,
    )
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    if not transcript or not transcript.strip():
        return ""

    llm = get_llm(temperature=0.3)

    map_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize this portion of a transcript concisely and accurately."),
            ("human", "{text}"),
        ]
    )
    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)
    chunk_summaries = []

    for idx, chunk in enumerate(chunks):
        chunk_summaries.append(map_chain.invoke({"text": chunk}))
        if CHUNK_DELAY_SECONDS > 0 and idx < len(chunks) - 1:
            time.sleep(CHUNK_DELAY_SECONDS)

    combined = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert summarizer. Combine these partial summaries "
                "into one clear, structured summary in bullet points.",
            ),
            ("human", "{text}"),
        ]
    )
    combined_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | combined_prompt
        | llm
        | StrOutputParser()
    )

    return combined_chain.invoke(combined).strip()


def generate_title(transcript: str) -> str:
    if not transcript or not transcript.strip():
        return "Untitled Video"

    llm = get_llm(temperature=0.3)

    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Based on the transcript, generate a short, clear title "
                    "(max 8 words). Only return the title, nothing else.",
                ),
                ("human", "{text}"),
            ]
        )
        | llm
        | StrOutputParser()
    )

    return title_chain.invoke(transcript[:4000]).strip()