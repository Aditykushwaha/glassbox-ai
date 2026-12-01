"""
GlassBox AI — LangGraph Agent
Implements the explainable agentic RAG pipeline using a StateGraph.

Graph topology:
  START
    → classify_query          (routes: RETRIEVAL | CALCULATOR | DIRECT)
    → retrieve_documents      (RETRIEVAL path only)
    → answer_generation       (RETRIEVAL path only)
    → grounding_evaluation    (RETRIEVAL path only, skipped on generation error)
    → END

  CALCULATOR path: classify_query → calculator → END
  DIRECT path:     classify_query → direct_response → END

State flows through nodes; each node appends to tools_called and latency.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.schemas import EvaluationResult, LatencyMetrics, SourceChunk
from app.services.calculator import calculate, extract_expression
from app.services.embedding_service import load_metadata
from app.services.evaluator import evaluate_grounding
from app.services.retrieval_service import retrieve_chunks

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Retry & error classification constants/helpers
# ─────────────────────────────────────────────────────────────────────────────

GEMINI_503_MAX_RETRIES = 1
GEMINI_RETRY_BASE_DELAY_S = 0.5
GEMINI_RETRY_MAX_JITTER_S = 0.5


def _is_503_error(exc: Exception) -> bool:
    """Return True if the exception represents a Gemini 503 UNAVAILABLE error."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 503:
        return True
    msg = str(exc).upper()
    return "503" in msg or "UNAVAILABLE" in msg


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if the exception represents a 429 rate-limit error."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _is_not_found_error(exc: Exception) -> bool:
    """Return True if the exception represents a 404 model-not-found error."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 404:
        return True
    msg = str(exc).upper()
    return "404" in msg or "NOT_FOUND" in msg


def _classify_gemini_error(exc: Exception) -> Tuple[str, str]:
    """Map raw Gemini exceptions to a clean (error_code, user_message) pair."""
    if _is_503_error(exc):
        return (
            "GEMINI_UNAVAILABLE",
            "The language model service is temporarily unavailable (503). Please try again shortly.",
        )
    if _is_rate_limit_error(exc):
        return (
            "GEMINI_RATE_LIMITED",
            "The language model API rate limit was exceeded (429). Please wait a moment and try again.",
        )
    if _is_not_found_error(exc):
        return (
            "GEMINI_MODEL_NOT_FOUND",
            "The configured language model is no longer available (404). Update GEMINI_MODEL in backend/.env.",
        )
    return (
        "GEMINI_GENERATION_ERROR",
        "The language model encountered an unexpected error while generating a response.",
    )


def _generate_content_with_retry(
    client: genai.Client,
    *,
    model: str,
    contents: Any,
    config: Optional[Any] = None,
    fallback_model: Optional[str] = None,
    max_retries: int = GEMINI_503_MAX_RETRIES,
    base_delay: float = GEMINI_RETRY_BASE_DELAY_S,
    max_jitter: float = GEMINI_RETRY_MAX_JITTER_S,
) -> Any:
    """
    Call client.models.generate_content with at most `max_retries` automatic
    retry on Gemini 503 UNAVAILABLE (with exponential backoff and jitter) or
    404 NOT_FOUND (when a distinct fallback_model is configured).
    """
    active_model = model

    for attempt in range(max_retries + 1):
        kwargs: Dict[str, Any] = {"model": active_model, "contents": contents}
        if config is not None:
            kwargs["config"] = config
        try:
            return client.models.generate_content(**kwargs)
        except Exception as exc:
            if _is_503_error(exc) and attempt < max_retries:
                delay = base_delay * (2 ** attempt) + random.uniform(0.0, max_jitter)
                if fallback_model and fallback_model != active_model:
                    logger.warning(
                        "Gemini 503 UNAVAILABLE on '%s' (attempt %d/%d); retrying with fallback '%s' in %.2fs.",
                        active_model,
                        attempt + 1,
                        max_retries + 1,
                        fallback_model,
                        delay,
                    )
                    active_model = fallback_model
                else:
                    logger.warning(
                        "Gemini 503 UNAVAILABLE on '%s' (attempt %d/%d); retrying in %.2fs.",
                        active_model,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                time.sleep(delay)
                continue

            if (
                _is_not_found_error(exc)
                and attempt < max_retries
                and fallback_model
                and fallback_model != active_model
            ):
                logger.warning(
                    "Gemini 404 NOT_FOUND on '%s' (attempt %d/%d); retrying with fallback '%s'.",
                    active_model,
                    attempt + 1,
                    max_retries + 1,
                    fallback_model,
                )
                active_model = fallback_model
                continue

            raise


# ─────────────────────────────────────────────────────────────────────────────
# Local intent detection helpers
# ─────────────────────────────────────────────────────────────────────────────

_GREETING_EXACT = {
    "hi",
    "hii",
    "hiii",
    "hello",
    "hey",
    "heyy",
    "yo",
    "sup",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
    "how are you doing",
    "whats up",
    "what's up",
    "thanks",
    "thank you",
    "thx",
    "bye",
    "goodbye",
    "see you",
    "who are you",
    "what can you do",
}

_CALC_PREFIX_RE = re.compile(
    r"^\s*(?:(?:calculate|compute|evaluate|solve|what\s+is|what's)\s+)?"
    r"([\d\s.+\-*/%^()]+)\s*\??\s*$",
    re.IGNORECASE,
)
_BINARY_OP_RE = re.compile(r"\d\s*[+\-*/%^]\s*[\d(]")

_DOCUMENT_KEYWORDS_RE = re.compile(
    r"\b(?:"
    r"(?:this|the|my|our|your|uploaded)\s+"
    r"(?:pdf|pdfs|document|documents|doc|docs|file|files|resume|cv|"
    r"paper|report|thesis|syllabus|notes|slides|assignment|lecture|textbook)|"
    r"my\s+uploaded|"
    r"(?:resume|cv|pdf|document|doc|file)\s+"
    r"(?:projects?|skills?|experience|education|summary|content|contents|details?|sections?)|"
    r"(?:summarize|summarise)\s+(?:the|this|my|our|uploaded)|"
    r"(?:page|chapter|section)\s+\d+|"
    r"according\s+to\s+(?:the|this|my|our|uploaded)|"
    r"(?:in|from|on|of)\s+(?:the|this|my|our|uploaded)\s+"
    r"(?:pdf|pdfs|doc|docs|document|documents|file|files|resume|cv|paper|report|notes|slides)"
    r")\b",
    re.IGNORECASE,
)


def _normalize_history(
    history: Optional[List[Any]],
    max_messages: int = 8,
) -> List[Dict[str, str]]:
    """Normalise incoming chat history into a bounded list of {role, content} dicts."""
    if not history:
        return []

    normalised: List[Dict[str, str]] = []
    for item in history:
        if isinstance(item, dict):
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
        else:
            role = str(getattr(item, "role", "")).strip().lower()
            content = str(getattr(item, "content", "")).strip()

        if role in {"user", "assistant"} and content:
            normalised.append({"role": role, "content": content})

    return normalised[-max_messages:]


def _format_history_block(
    history: Optional[List[Dict[str, str]]],
    max_messages: int = 8,
    max_chars_per_msg: int = 1200,
) -> str:
    """Format recent conversation messages as readable context for LLM prompts."""
    items = _normalize_history(history, max_messages=max_messages)
    if not items:
        return "(No prior conversation history)"

    lines: List[str] = []
    for item in items:
        speaker = "User" if item["role"] == "user" else "Assistant"
        text = item["content"]
        if len(text) > max_chars_per_msg:
            text = text[:max_chars_per_msg].rstrip() + "…"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def _has_uploaded_documents() -> bool:
    """Return True if at least one document is recorded in persisted metadata."""
    try:
        return bool(load_metadata())
    except Exception as exc:
        logger.warning("Could not check uploaded document metadata: %s", exc)
        return False


def _is_obvious_greeting(query: str) -> bool:
    """Return True for short, obvious conversational greetings."""
    cleaned = re.sub(r"[!?.,]+$", "", query.strip().lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned in _GREETING_EXACT


def _is_obvious_calculator_query(query: str) -> bool:
    """Return True for clear arithmetic expressions."""
    match = _CALC_PREFIX_RE.match(query.strip())
    if not match:
        return False
    expr = match.group(1)
    return bool(_BINARY_OP_RE.search(expr))


def _is_obvious_document_query(query: str) -> bool:
    """Return True when the query clearly asks about document content."""
    return bool(_DOCUMENT_KEYWORDS_RE.search(query))


def _detect_local_intent(
    query: str,
    document_ids: Optional[List[str]],
    has_uploaded_docs: bool,
) -> Optional[Tuple[str, str]]:
    """
    Fast, deterministic intent detection for obvious queries.
    Returns (route, reason) or None when LLM classification is needed.
    """
    if document_ids:
        return (
            "RETRIEVAL",
            "Explicit document filter provided; routing to document retrieval.",
        )

    if _is_obvious_greeting(query):
        return (
            "DIRECT",
            "Local intent detection matched a conversational greeting.",
        )

    if _is_obvious_calculator_query(query):
        return (
            "CALCULATOR",
            "Local intent detection matched an arithmetic calculation.",
        )

    if has_uploaded_docs and _is_obvious_document_query(query):
        return (
            "RETRIEVAL",
            "Local intent detection matched a document-related query with uploaded documents.",
        )

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Agent State
# ─────────────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    # Input
    query: str
    top_k: int
    document_ids: Optional[List[str]]
    history: List[Dict[str, str]]

    # Routing
    route: str           # RETRIEVAL | CALCULATOR | DIRECT
    route_reason: str
    routing_method: str  # deterministic | llm | fallback

    # Retrieval
    retrieved_chunks: List[SourceChunk]

    # Generation
    answer: str

    # Evaluation
    evaluation: Optional[EvaluationResult]

    # Observability
    tools_called: List[str]
    latency: Dict[str, float]   # {retrieval_ms, generation_ms, evaluation_ms, total_ms}

    # Error tracking
    error: Optional[str]


# ─────────────────────────────────────────────────────────────────────────────
# Gemini client helper
# ─────────────────────────────────────────────────────────────────────────────

def _client() -> genai.Client:
    return genai.Client(api_key=settings.gemini_api_key)


# ─────────────────────────────────────────────────────────────────────────────
# Node 1: classify_query
# ─────────────────────────────────────────────────────────────────────────────

CLASSIFY_PROMPT = """You are a query router for GlassBox AI. Classify the user's current query into exactly one of three routes: RETRIEVAL, CALCULATOR, or DIRECT.

Uploaded Documents Available: {docs_available}

Recent Conversation History:
{history}

Current User Query: {query}

Route Definitions:
- RETRIEVAL: Choose ONLY when the user explicitly asks about uploaded PDF documents (e.g., summarizing a file, checking skills/projects in a resume, reading a page/section) OR asks a follow-up referring to an ongoing document-grounded discussion (e.g., "explain the second project", "what else does it mention?").
- CALCULATOR: Choose ONLY for explicit mathematical calculations, arithmetic expressions, or numerical computations that can be evaluated programmatically (e.g., "2 + 2", "2^10 + 150"). Do NOT choose CALCULATOR for conceptual questions mentioning "score" or "calculate" (e.g., "what information do you need to calculate the ATS score?").
- DIRECT: Choose for general conversation, greetings, personal statements or follow-ups about things shared in chat (e.g., "My name is Adity", "What is my name?"), general technical/programming/AI explanations (e.g., "What is RAG?", "Explain LangGraph", "What are embeddings?", "Why is Python used in AI?"), clarifications or meta-questions (e.g., "What information do you need to calculate the ATS score?"), and questions that do not require uploaded document evidence.

CRITICAL RULE:
- Uploaded Documents Available being "yes" MUST NOT by itself push general technical questions, personal chat questions, or clarification questions into RETRIEVAL.

Respond with ONLY a JSON object in this exact format:
{{"route": "RETRIEVAL|CALCULATOR|DIRECT", "reason": "one sentence explanation"}}"""


def classify_query(state: AgentState) -> Dict[str, Any]:
    """Node: classify the query into RETRIEVAL, CALCULATOR, or DIRECT."""
    query = state["query"]
    document_ids = state.get("document_ids")
    history = state.get("history") or []
    has_uploaded_docs = bool(document_ids) or _has_uploaded_documents()
    logger.info(
        "Classifying query: %r (docs_available=%s, history_len=%d)",
        query[:80],
        has_uploaded_docs,
        len(history),
    )

    local_match = _detect_local_intent(query, document_ids, has_uploaded_docs)
    if local_match is not None:
        route, reason = local_match
        logger.info("Local route: %s — %s", route, reason)
        return {
            "route": route,
            "route_reason": reason,
            "routing_method": "deterministic",
            "tools_called": ["classify_query"],
            "latency": {},
        }

    client = _client()
    prompt = CLASSIFY_PROMPT.format(
        query=query,
        docs_available="yes" if has_uploaded_docs else "no",
        history=_format_history_block(history, max_messages=6, max_chars_per_msg=500),
    )

    default_route = "RETRIEVAL" if has_uploaded_docs else "DIRECT"
    route = default_route
    routing_method = "llm"
    reason = (
        "Defaulting to document retrieval because uploaded documents are available."
        if has_uploaded_docs
        else "Defaulting to direct response."
    )

    try:
        response = _generate_content_with_retry(
            client,
            model=settings.gemini_model,
            fallback_model=getattr(settings, "gemini_fallback_model", None),
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        raw = (response.text or "").strip()

        # Parse JSON
        parsed_valid_route = True
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: regex extraction
            m = re.search(r'"route"\s*:\s*"(\w+)"', raw)
            r_m = re.search(r'"reason"\s*:\s*"([^"]+)"', raw)
            if not m:
                parsed_valid_route = False
            data = {
                "route": m.group(1) if m else default_route,
                "reason": r_m.group(1) if r_m else "Classifier returned non-JSON output; applied fallback route.",
            }

        raw_route = str(data.get("route", default_route)).upper()
        if raw_route not in {"RETRIEVAL", "CALCULATOR", "DIRECT"}:
            raw_route = default_route
            routing_method = "fallback"
            reason = (
                f"Classifier returned invalid route; falling back to {default_route.lower()}."
            )
        elif not parsed_valid_route:
            routing_method = "fallback"
            reason = str(data.get("reason", ""))
        else:
            reason = str(data.get("reason", ""))

        route = raw_route

    except Exception as exc:
        error_code, _ = _classify_gemini_error(exc)
        logger.warning(
            "Classification failed (%s: %s) — falling back to %s.",
            error_code,
            exc,
            default_route,
        )
        route = default_route
        routing_method = "fallback"
        if has_uploaded_docs:
            reason = (
                f"Classifier unavailable ({error_code}); preferring document retrieval "
                "because uploaded documents are available."
            )
        else:
            reason = (
                f"Classifier unavailable ({error_code}); no uploaded documents found, "
                "defaulting to direct response."
            )

    logger.info("Route: %s (%s) — %s", route, routing_method, reason)
    return {
        "route": route,
        "route_reason": reason,
        "routing_method": routing_method,
        "tools_called": ["classify_query"],
        "latency": {},
    }


def _route_selector(state: AgentState) -> str:
    """Conditional edge: map route string to node name."""
    route = state.get("route", "DIRECT")
    return {
        "RETRIEVAL": "retrieve_documents",
        "CALCULATOR": "calculator",
        "DIRECT": "direct_response",
    }.get(route, "direct_response")


def _after_answer_generation(state: AgentState) -> str:
    """Conditional edge: skip grounding evaluation when generation fails or no chunks exist."""
    if state.get("error") or not state.get("retrieved_chunks"):
        return END
    return "grounding_evaluation"


# ─────────────────────────────────────────────────────────────────────────────
# Node 2a: retrieve_documents (RETRIEVAL path)
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_documents(state: AgentState) -> Dict[str, Any]:
    """Node: embed query and fetch top-k similar chunks from ChromaDB."""
    query = state["query"]
    top_k = state.get("top_k", settings.retrieval_top_k)
    document_ids = state.get("document_ids")

    logger.info("Retrieving documents (top_k=%d, doc_filter=%s)…", top_k, document_ids)

    chunks, retrieval_ms = retrieve_chunks(
        query=query, top_k=top_k, document_ids=document_ids
    )

    tools = list(state.get("tools_called", []))
    tools.append("retrieve_documents")

    latency = dict(state.get("latency", {}))
    latency["retrieval_ms"] = retrieval_ms

    return {
        "retrieved_chunks": chunks,
        "tools_called": tools,
        "latency": latency,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2b: calculator (CALCULATOR path)
# ─────────────────────────────────────────────────────────────────────────────

def calculator(state: AgentState) -> Dict[str, Any]:
    """Node: extract and evaluate arithmetic expression from query."""
    query = state["query"]
    expression = extract_expression(query)

    logger.info("Calculator: expression=%r", expression)
    calc_result = calculate(expression)

    if calc_result["success"]:
        norm = calc_result["normalised_expression"]
        formatted = calc_result["formatted_result"]
        answer = (
            f"**Result:** `{norm}` = **{formatted}**\n\n"
            f"*(Calculated using the safe arithmetic engine)*"
        )
        if norm != expression:
            answer += f"\n\nNote: `^` was treated as exponentiation (`**`)."
    else:
        answer = (
            f"I could not evaluate the expression `{expression}`.\n\n"
            f"**Error:** {calc_result['error']}\n\n"
            "Supported operations: `+  -  *  /  //  %  **` (or `^` for exponentiation). "
            "Parentheses are supported."
        )

    tools = list(state.get("tools_called", []))
    tools.append("calculator")

    return {
        "answer": answer,
        "retrieved_chunks": [],
        "evaluation": None,
        "tools_called": tools,
        "latency": {
            "retrieval_ms": 0.0,
            "generation_ms": 0.0,
            "evaluation_ms": 0.0,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2c: direct_response (DIRECT path)
# ─────────────────────────────────────────────────────────────────────────────

DIRECT_PROMPT = """You are GlassBox AI, an intelligent, helpful general-purpose AI assistant and technical tutor.

## Recent Conversation History
{history}

## Current User Message
User: {query}

## Instructions
1. Answer general, technical, programming, and AI questions clearly, accurately, and concisely.
2. Use Recent Conversation History to understand follow-up questions and remember information shared earlier by the user in this active conversation (such as their name, goals, or previous questions).
3. If a request requires missing inputs or context (for example, evaluating a resume's ATS score without a target job description or resume), do NOT invent a score or guess blindly; clearly explain what information is missing and ask for it.
4. Never invent a universal ATS score without a defined evaluation method and a target job description.
5. If you are uncertain about something or lack facts, admit uncertainty honestly instead of fabricating facts, and avoid unnecessary refusals.
6. Do not claim to have read uploaded PDFs unless the user explicitly retrieves document content."""


def direct_response(state: AgentState) -> Dict[str, Any]:
    """Node: generate a direct conversational response without retrieval."""
    query = state["query"]
    history = state.get("history") or []
    t0 = time.monotonic()

    client = _client()
    answer = "I'm sorry, I could not generate a response."
    error_code: Optional[str] = None

    try:
        response = _generate_content_with_retry(
            client,
            model=settings.gemini_model,
            fallback_model=getattr(settings, "gemini_fallback_model", None),
            contents=DIRECT_PROMPT.format(
                query=query,
                history=_format_history_block(history, max_messages=8),
            ),
        )
        answer = response.text or answer
    except Exception as exc:
        error_code, user_msg = _classify_gemini_error(exc)
        logger.error("Direct response generation failed (%s): %s", error_code, exc)
        answer = user_msg

    generation_ms = round((time.monotonic() - t0) * 1000, 2)

    tools = list(state.get("tools_called", []))
    tools.append("direct_response")

    return {
        "answer": answer,
        "retrieved_chunks": [],
        "evaluation": None,
        "tools_called": tools,
        "error": error_code,
        "latency": {
            "retrieval_ms": 0.0,
            "generation_ms": generation_ms,
            "evaluation_ms": 0.0,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 3: answer_generation (RETRIEVAL path)
# ─────────────────────────────────────────────────────────────────────────────

GENERATION_PROMPT = """You are GlassBox AI, an explainable AI assistant answering questions about uploaded PDF documents.

## Retrieved Document Excerpts (Ground-Truth Document Evidence)

{context}

## Recent Conversation History (Conversational Context Only — NOT Document Evidence)

{history}

## User Question
{query}

## Instructions
1. Base all factual claims about the uploaded documents strictly on the Retrieved Document Excerpts above.
2. Cite document facts using this format: (Source: filename.pdf, Page X). Keep all citations tied strictly to the retrieved excerpts above.
3. Use Recent Conversation History ONLY to resolve follow-up references (such as "the second project", "that section", or a target job description shared earlier in chat). NEVER treat conversation history as evidence from uploaded PDFs and NEVER cite conversation history as a PDF source.
4. Handling missing external inputs and clarifications:
   - If the user asks for an evaluation, comparison, or score that requires external criteria missing from the question, conversation history, and documents (such as calculating an ATS score without a target job description or internship role), do NOT invent a universal ATS score and do NOT give only a generic refusal. Ask clearly for the missing input.
   - Specifically, for an ATS score or compatibility request without a job description/role, respond clearly along these lines: "To evaluate your resume's ATS compatibility, please share the target job description or internship role. I can then compare your resume against the job requirements, relevant skills, experience and keywords."
   - If a target job description IS provided in the question or conversation history, compare the retrieved resume excerpts against those requirements while keeping all resume claims cited to the retrieved chunks (and do not invent an arbitrary numerical ATS score without a defined scoring formula).
5. If the user asks solely about facts that should appear in the uploaded documents and the retrieved excerpts genuinely do not contain enough information, say explicitly: "The uploaded documents do not provide sufficient information to answer this question." and briefly clarify what detail is missing if helpful.
6. Do NOT invent facts, page numbers, or citations. Do NOT use general knowledge to fill gaps in document claims.

Provide a clear, well-structured answer:"""


def answer_generation(state: AgentState) -> Dict[str, Any]:
    """Node: generate a grounded answer from retrieved chunks."""
    query = state["query"]
    history = state.get("history") or []
    chunks: List[SourceChunk] = state.get("retrieved_chunks", [])
    t0 = time.monotonic()

    if not chunks:
        answer = (
            "No relevant document content was found for your question. "
            "Please upload a PDF document that covers this topic, or try rephrasing your question."
        )
        generation_ms = round((time.monotonic() - t0) * 1000, 2)
        tools = list(state.get("tools_called", []))
        tools.append("answer_generation")
        latency = dict(state.get("latency", {}))
        latency["generation_ms"] = generation_ms
        return {"answer": answer, "tools_called": tools, "latency": latency}

    # Build context string from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[{i+1}] File: {chunk.filename} | Page: {chunk.page_number} | "
            f"Similarity: {chunk.cosine_similarity:.3f}\n{chunk.text}"
        )
    context = "\n\n---\n\n".join(context_parts)

    client = _client()
    answer = "I could not generate an answer. Please try again."
    error_code: Optional[str] = None

    try:
        response = _generate_content_with_retry(
            client,
            model=settings.gemini_model,
            fallback_model=getattr(settings, "gemini_fallback_model", None),
            contents=GENERATION_PROMPT.format(
                query=query,
                context=context,
                history=_format_history_block(history, max_messages=8),
            ),
        )
        answer = response.text or answer
    except Exception as exc:
        error_code, user_msg = _classify_gemini_error(exc)
        logger.error("Answer generation failed (%s): %s", error_code, exc)
        answer = (
            f"{user_msg} Relevant excerpts from your uploaded documents were still "
            "retrieved and are included below."
        )

    generation_ms = round((time.monotonic() - t0) * 1000, 2)

    tools = list(state.get("tools_called", []))
    tools.append("answer_generation")

    latency = dict(state.get("latency", {}))
    latency["generation_ms"] = generation_ms

    return {
        "answer": answer,
        "error": error_code,
        "tools_called": tools,
        "latency": latency,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 4: grounding_evaluation (RETRIEVAL path)
# ─────────────────────────────────────────────────────────────────────────────

def grounding_evaluation(state: AgentState) -> Dict[str, Any]:
    """Node: run LLM-as-Judge evaluation on the generated answer."""
    query = state["query"]
    answer = state.get("answer", "")
    chunks: List[SourceChunk] = state.get("retrieved_chunks", [])

    evaluation, evaluation_ms = evaluate_grounding(
        question=query, answer=answer, chunks=chunks
    )

    tools = list(state.get("tools_called", []))
    tools.append("grounding_evaluation")

    latency = dict(state.get("latency", {}))
    latency["evaluation_ms"] = evaluation_ms

    return {"evaluation": evaluation, "tools_called": tools, "latency": latency}


# ─────────────────────────────────────────────────────────────────────────────
# Graph compilation
# ─────────────────────────────────────────────────────────────────────────────

def build_graph():
    """Build and compile the LangGraph StateGraph."""
    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("classify_query", classify_query)
    workflow.add_node("retrieve_documents", retrieve_documents)
    workflow.add_node("answer_generation", answer_generation)
    workflow.add_node("grounding_evaluation", grounding_evaluation)
    workflow.add_node("calculator", calculator)
    workflow.add_node("direct_response", direct_response)

    # Entry point
    workflow.add_edge(START, "classify_query")

    # Conditional routing after classification
    workflow.add_conditional_edges(
        "classify_query",
        _route_selector,
        {
            "retrieve_documents": "retrieve_documents",
            "calculator": "calculator",
            "direct_response": "direct_response",
        },
    )

    # RETRIEVAL path: retrieve → generate → (evaluate on success | END on error)
    workflow.add_edge("retrieve_documents", "answer_generation")
    workflow.add_conditional_edges(
        "answer_generation",
        _after_answer_generation,
        {
            "grounding_evaluation": "grounding_evaluation",
            END: END,
        },
    )
    workflow.add_edge("grounding_evaluation", END)

    # Other paths: → END
    workflow.add_edge("calculator", END)
    workflow.add_edge("direct_response", END)

    return workflow.compile()


# Compile once at import time
graph = build_graph()
logger.info("LangGraph StateGraph compiled successfully.")


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────

def run_agent(
    query: str,
    top_k: int = 5,
    document_ids: Optional[List[str]] = None,
    history: Optional[List[Any]] = None,
) -> AgentState:
    """
    Execute the full agent pipeline for a user query.

    Returns the final AgentState with all fields populated.
    """
    t0 = time.monotonic()

    initial_state: AgentState = {
        "query": query,
        "top_k": top_k,
        "document_ids": document_ids,
        "history": _normalize_history(history, max_messages=8),
        "route": "",
        "route_reason": "",
        "routing_method": "",
        "retrieved_chunks": [],
        "answer": "",
        "evaluation": None,
        "tools_called": [],
        "latency": {},
        "error": None,
    }

    result = graph.invoke(initial_state)

    total_ms = round((time.monotonic() - t0) * 1000, 2)
    result["latency"]["total_ms"] = total_ms

    return result
