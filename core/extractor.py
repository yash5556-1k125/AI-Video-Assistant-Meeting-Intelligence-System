import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

load_dotenv()

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash")


def get_llm(temperature: float = 0.2):
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment / .env")

    primary_llm = ChatGoogleGenerativeAI(
        model=PRIMARY_MODEL,
        api_key=api_key,
        temperature=temperature,
        max_retries=5,
    )

    if FALLBACK_MODEL and FALLBACK_MODEL != PRIMARY_MODEL:
        fallback_llm = ChatGoogleGenerativeAI(
            model=FALLBACK_MODEL,
            api_key=api_key,
            temperature=temperature,
            max_retries=3,
        )
        return primary_llm.with_fallbacks([fallback_llm])

    return primary_llm


def build_chain(system_prompt: str):
    llm = get_llm()
    return (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )


def extract_action_items(transcript: str) -> str:
    if not transcript or not transcript.strip():
        return "No action items found."

    chain = build_chain(
        "You are an expert analyst. Analyze the transcript and extract all action items, "
        "tasks, next steps, follow-ups, and practical recommendations mentioned or implied.\n\n"
        "For each item, provide:\n"
        "- Task: Clear, specific description of the task or action\n"
        "- Owner: Responsible person, team, or role (if none named, write 'Team', 'Presenter', or 'Developer')\n"
        "- Deadline: Specific date, milestone, or timeline (if not mentioned, write 'Next milestone' or 'Not specified')\n\n"
        "Format strictly as a numbered list (1., 2., 3., etc.). "
        "Be thorough. Extract all meaningful actionable tasks, steps, or takeaways."
    )

    return chain.invoke(transcript)


def extract_key_decisions(transcript: str) -> str:
    if not transcript or not transcript.strip():
        return "No key decisions found."

    chain = build_chain(
        "You are an expert analyst. Analyze the transcript and extract all key decisions, "
        "agreed milestones, architectural or technical choices, consensus reached, and strategic conclusions.\n\n"
        "For each decision, provide:\n"
        "- Decision: What was chosen, decided, agreed upon, or concluded\n"
        "- Rationale/Context: The technical reason, motivation, or business impact behind it (if mentioned)\n\n"
        "Format strictly as a numbered list (1., 2., 3., etc.). "
        "Be thorough. Capture technical architecture decisions, tool choices, agreements, and key takeaways."
    )
    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    if not transcript or not transcript.strip():
        return "No open questions found."

    chain = build_chain(
        "From the transcript, extract all unresolved questions, dilemmas, topics needing follow-up, "
        "or open inquiries raised during the session.\n\n"
        "Format strictly as a numbered list (1., 2., 3., etc.). "
        "If all topics were resolved or no questions were left open, reply with 'None'."
    )
    return chain.invoke(transcript)