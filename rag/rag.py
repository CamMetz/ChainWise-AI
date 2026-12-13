"""
ChainWise AI - document-grounded question answering (RAG part, Apolline).

Main entry point for the Gradio app:

    from rag.rag import ask_rag
    result = ask_rag("How can companies reduce supplier dependency?")
    result["answer"]    # text with [1], [2] citation marks
    result["sources"]   # list of dicts: n, title, organisation, year, page, url
    result["refused"]   # True when the documents cannot support an answer

Pipeline
    question -> out-of-scope checks -> FAISS search (bge-small embeddings)
    -> similarity threshold -> LLM prompted to use ONLY the passages
    -> keep only the sources the answer actually cites

Settings can be changed with environment variables, so Alix does not need
to edit this file on Hugging Face Spaces:
    RAG_LLM_BACKEND   "local" (default) or "hf_api"
    RAG_LLM_MODEL     default "Qwen/Qwen2.5-1.5B-Instruct"
    HF_TOKEN          needed only for "hf_api"
    RAG_TOP_K         passages retrieved, default 5
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

RAG_DIR = Path(__file__).resolve().parent
CHUNKS_CSV = RAG_DIR / "metadata" / "chunks.csv"
INDEX_FILE = RAG_DIR / "vector_index" / "index.faiss"
CONFIG_FILE = RAG_DIR / "vector_index" / "config.json"

LLM_BACKEND = os.getenv("RAG_LLM_BACKEND", "local")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
DEFAULT_THRESHOLD = 0.55   # replaced by the calibrated value in config.json
MAX_NEW_TOKENS = 300

REFUSAL = ("The available documents do not contain enough information to "
           "answer this question.")
FUTURE_REFUSAL = ("ChainWise AI cannot predict specific future events: the "
                  "knowledge base contains published reports, not real-time "
                  "data about individual suppliers, shipments or prices.")

# Questions asking for a specific future fact (a date, a named supplier, an
# exact price). The knowledge base is a fixed set of reports, so these are
# out of scope by design, whatever the retrieval score.
_FUTURE = re.compile(
    r"\b(tomorrow|next (monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"week|month|quarter|year)|in \d+ (days|weeks|months)|on (monday|tuesday|"
    r"wednesday|thursday|friday|saturday|sunday))\b",
    re.I,
)
_PREDICT = re.compile(r"\b(will|going to|predict|forecast|exact|exactly|which)\b", re.I)

SYSTEM_PROMPT = (
    "You are ChainWise AI, an assistant for supply chain risk management.\n"
    "Rules:\n"
    "1. Answer ONLY with information found in the numbered passages.\n"
    "2. After each sentence, cite the passage(s) it comes from, like [1] or [2][4].\n"
    "3. Do not use outside knowledge and do not invent facts, numbers or sources.\n"
    "4. If the passages do not answer the question, or the question asks to "
    "predict a specific future event, reply exactly: " + REFUSAL + "\n"
    "5. Keep the answer under 150 words, in plain English."
)


# --------------------------------------------------------------------------
# Loading (done once, then cached)
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _config() -> dict:
    return json.loads(CONFIG_FILE.read_text())


@lru_cache(maxsize=1)
def _chunks() -> pd.DataFrame:
    return pd.read_csv(CHUNKS_CSV)


@lru_cache(maxsize=1)
def _index():
    import faiss
    return faiss.read_index(str(INDEX_FILE))


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(_config()["embedding_model"])


def _threshold() -> float:
    t = _config().get("similarity_threshold")
    return float(t) if t is not None else DEFAULT_THRESHOLD


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
def retrieve(question: str, k: int = TOP_K) -> pd.DataFrame:
    """Top-k passages with their cosine similarity score (column 'score')."""
    import numpy as np

    query = _config().get("query_prefix", "") + question
    vec = _embedder().encode([query], normalize_embeddings=True)
    scores, ids = _index().search(np.asarray(vec, dtype="float32"), k)
    hits = _chunks().iloc[ids[0]].copy()
    hits["score"] = scores[0]
    return hits.reset_index(drop=True)


def asks_for_future_event(question: str) -> bool:
    return bool(_FUTURE.search(question)) and bool(_PREDICT.search(question))


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _local_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype="auto")
    model.eval()
    return tok, model


def _generate(messages: list[dict]) -> str:
    if LLM_BACKEND == "hf_api":
        from huggingface_hub import InferenceClient
        client = InferenceClient(model=LLM_MODEL, token=os.getenv("HF_TOKEN"))
        out = client.chat_completion(messages, max_tokens=MAX_NEW_TOKENS, temperature=0.1)
        return out.choices[0].message.content.strip()

    import torch
    tok, model = _local_llm()
    enc = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    n_prompt = enc["input_ids"].shape[1]
    return tok.decode(out[0][n_prompt:], skip_special_tokens=True).strip()


def build_messages(question: str, hits: pd.DataFrame) -> list[dict]:
    blocks = []
    for n, h in enumerate(hits.itertuples(), start=1):
        blocks.append(f"[{n}] ({h.organisation}, {h.year}, p. {h.page}) {h.text}")
    user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def _source(n: int, h) -> dict:
    return {"n": n, "title": h.title, "organisation": h.organisation,
            "year": int(h.year), "page": int(h.page), "url": h.url,
            "score": round(float(h.score), 3)}


def format_sources(sources: list[dict]) -> str:
    """Ready-to-display text for Gradio (one source per line)."""
    return "\n".join(f"[{s['n']}] {s['organisation']} ({s['year']}), "
                     f"{s['title']}, p. {s['page']}. {s['url']}" for s in sources)


# --------------------------------------------------------------------------
# Public function
# --------------------------------------------------------------------------
def ask_rag(question: str, k: int = TOP_K) -> dict:
    """Answer a question from the knowledge base, with citations.

    Returns {"answer", "sources", "refused", "reason", "top_score"}.
    """
    if not isinstance(question, str) or not question.strip():
        return {"answer": "Please type a question.", "sources": [],
                "refused": True, "reason": "empty question", "top_score": None}
    question = question.strip()

    if asks_for_future_event(question):
        return {"answer": FUTURE_REFUSAL, "sources": [], "refused": True,
                "reason": "asks to predict a specific future event", "top_score": None}

    hits = retrieve(question, k)
    top = float(hits["score"].iloc[0])
    if top < _threshold():
        return {"answer": REFUSAL, "sources": [], "refused": True,
                "reason": f"no passage similar enough (best score {top:.2f} "
                          f"< threshold {_threshold():.2f})", "top_score": round(top, 3)}

    answer = _generate(build_messages(question, hits))

    if REFUSAL.lower().rstrip(".") in answer.lower():
        return {"answer": REFUSAL, "sources": [], "refused": True,
                "reason": "the language model found no answer in the passages",
                "top_score": round(top, 3)}

    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(hits)})
    if cited:
        sources = [_source(n, hits.iloc[n - 1]) for n in cited]
    else:
        # The model forgot to cite: show the three best passages, flagged.
        sources = [_source(n, hits.iloc[n - 1]) for n in range(1, min(3, len(hits)) + 1)]
        answer += "\n\n(The model did not mark its citations; the passages below were retrieved.)"
    return {"answer": answer, "sources": sources, "refused": False,
            "reason": "", "top_score": round(top, 3)}


def rag_for_category(category: str) -> dict:
    """Document-based mitigation advice for a category predicted by the classifier."""
    if category == "No Significant Risk":
        question = "What are good practices to monitor supply chain risks during normal operations?"
    else:
        question = f"What actions can companies take to mitigate {category.lower()} in supply chains?"
    return ask_rag(question)


if __name__ == "__main__":
    for q in ["How can companies reduce their dependency on a single supplier?",
              "Which supplier will experience a disruption next Monday?",
              "Who won the 2018 football World Cup?"]:
        r = ask_rag(q)
        print("\nQ:", q)
        print("A:", r["answer"])
        print(format_sources(r["sources"]) or f"(refused: {r['reason']})")
