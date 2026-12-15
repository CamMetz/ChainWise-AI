"""
ChainWise AI — Supply Chain Risk Management Assistant (Gradio app, Alix).

Pipeline for an incident:
    text -> Camille's DistilBERT classifier (Hugging Face Hub)
         -> Juliette's risk engine (src/risk_engine.py): risk level, reasons, actions
         -> Apolline's RAG (rag/rag.py): documented mitigation ideas with sources
Second tab: free questions answered by the RAG with citations.

Every module is loaded defensively: if one is missing or broken, the app still
starts and the "About / module status" panel says what is not connected.
"""

import os
from functools import lru_cache

# ZeroGPU (Hugging Face Spaces): `spaces` must be imported before torch.
# Locally the package is absent and everything runs on CPU as before.
try:
    import spaces
except ImportError:
    spaces = None
ON_ZEROGPU = spaces is not None and bool(os.getenv("SPACES_ZERO_GPU"))

import gradio as gr

# ---------------------------------------------------------------------------
# 1. Classifier (Camille) — loaded from the Hugging Face Hub
# ---------------------------------------------------------------------------
MODEL_ID = os.getenv("CHAINWISE_MODEL_ID", "CamMetz/chainwise-distilbert-supply-chain-v4")


@lru_cache(maxsize=1)
def _classifier():
    from transformers import pipeline
    return pipeline("text-classification", model=MODEL_ID, tokenizer=MODEL_ID, device=-1)


def classify_probabilities(text):
    """{category: probability} for the five categories."""
    scores = _classifier()(text, truncation=True, top_k=None)
    if scores and isinstance(scores[0], list):
        scores = scores[0]
    return {s["label"]: float(s["score"]) for s in scores}


CLASSIFIER_SOURCE = f"Hugging Face model `{MODEL_ID}`"

# ---------------------------------------------------------------------------
# 2. Risk engine (Juliette) — src/risk_engine.py
# ---------------------------------------------------------------------------
try:
    from src.risk_engine import assess_risk as _assess_risk

    def assess(text, probs):
        return _assess_risk(text, probs).to_dict()

    RULES_SOURCE = "`src/risk_engine.py`"
except Exception as _rules_err:
    _FALLBACK = {
        "Supplier Disruption": ("High", ["Identify alternative suppliers", "Increase supplier diversification"]),
        "Transportation Delay": ("Medium", ["Consider alternative routes", "Contact backup carriers"]),
        "Inventory Shortage": ("High", ["Review safety stock levels", "Prioritise critical products"]),
        "Demand/Supply Disruption": ("High", ["Adjust procurement plans", "Review demand forecasts"]),
        "No Significant Risk": ("Low", ["Continue monitoring", "Maintain normal operations"]),
    }

    def assess(text, probs):
        cat, p = max(probs.items(), key=lambda kv: kv[1])
        level, recs = _FALLBACK.get(cat, ("Medium", ["Review the incident manually"]))
        return {"category": cat, "confidence": round(p, 3), "risk_level": level,
                "needs_review": p < 0.35, "out_of_scope": False,
                "why": [f"Predicted category '{cat}' ({p:.0%}); simplified placeholder rule."],
                "recommendations": recs}

    RULES_SOURCE = f"placeholder rules (src/risk_engine.py not loaded: {_rules_err})"

# ---------------------------------------------------------------------------
# 3. RAG (Apolline) — rag/rag.py
# ---------------------------------------------------------------------------
try:
    import rag.rag as _rag

    # rag.py looks for rag/vector_index and rag/metadata/chunks.csv, but the
    # repository stores them under rag/rag_outputs/. Use those if needed.
    _alt = _rag.RAG_DIR / "rag_outputs"
    if not _rag.INDEX_FILE.exists() and (_alt / "vector_index" / "index.faiss").exists():
        _rag.INDEX_FILE = _alt / "vector_index" / "index.faiss"
        _rag.CONFIG_FILE = _alt / "vector_index" / "config.json"
    if not _rag.CHUNKS_CSV.exists() and (_alt / "metadata" / "chunks.csv").exists():
        _rag.CHUNKS_CSV = _alt / "metadata" / "chunks.csv"

    ask_rag = _rag.ask_rag
    _rag_for_category = getattr(_rag, "rag_for_category", None)
    RAG_READY = _rag.INDEX_FILE.exists() and _rag.CHUNKS_CSV.exists()

    # On a ZeroGPU Space: load the language model once at startup, put it on
    # the GPU, and run only the text generation inside a GPU slot.
    _device_note = "CPU"
    if RAG_READY and ON_ZEROGPU and _rag.LLM_BACKEND == "local":
        try:
            # The retrieval model must stay on CPU: on ZeroGPU, CUDA looks
            # available everywhere, but may only be used inside @spaces.GPU.
            from sentence_transformers import SentenceTransformer
            _emb = SentenceTransformer(_rag._config()["embedding_model"], device="cpu")
            _rag._embedder = lambda: _emb

            _tok, _llm = _rag._local_llm()
            _llm.to("cuda")
            _rag._generate = spaces.GPU(duration=60)(_rag._generate)
            _device_note = "ZeroGPU"
        except Exception as _gpu_err:
            _device_note = f"CPU (ZeroGPU setup failed: {_gpu_err})"

    RAG_SOURCE = (f"`rag/rag.py` (LLM: {_rag.LLM_MODEL}, {_rag.LLM_BACKEND} backend, {_device_note})"
                  if RAG_READY else "`rag/rag.py` found, but index.faiss or chunks.csv is missing")
except Exception as _rag_err:
    _rag_for_category = None
    RAG_READY = False
    RAG_SOURCE = f"not connected (rag/rag.py not loaded: {_rag_err})"

    def ask_rag(question):
        return {"answer": "The document assistant is not connected.", "sources": [],
                "refused": True, "reason": "RAG module not available"}


@lru_cache(maxsize=8)
def rag_for_category(category):
    """Same question for a given category every time, so the answer is cached."""
    if _rag_for_category is not None:
        return _rag_for_category(category)
    return ask_rag(f"What actions can companies take to mitigate {category.lower()} in supply chains?")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
RISK_BADGE = {"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🟢 Low"}


def format_sources_md(sources):
    if not sources:
        return "_No sources._"
    lines = []
    for i, s in enumerate(sources, 1):
        if not isinstance(s, dict):
            lines.append(f"- {s}")
            continue
        n = s.get("n", i)
        org = s.get("organisation") or s.get("organization") or ""
        year = s.get("year", "")
        title = s.get("title", "Untitled")
        page = s.get("page")
        url = s.get("url", "")
        head = f"{org} ({year})" if org else ""
        text = f"[{n}] {head}, *{title}*" if head else f"[{n}] *{title}*"
        if page not in (None, ""):
            text += f", p. {page}"
        if url:
            text += f" — [link]({url})"
        lines.append(f"- {text}")
    return "\n".join(lines)


def render_rag(res, refused_note):
    if res.get("refused"):
        msg = f"ℹ️ {res.get('answer') or refused_note}"
        if res.get("reason"):
            msg += f"\n\n_Reason: {res['reason']}_"
        return msg
    note = ""
    if res.get("citation_mode") == "automatic":
        note = ("\n\n_Citation marks [n] were added automatically by matching each sentence "
                "to the closest retrieved passage._")
    return (f"{res.get('answer', '')}{note}\n\n**Sources**\n\n"
            f"{format_sources_md(res.get('sources'))}")


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def run_classification(text, use_rag):
    text = (text or "").strip()
    if len(text.split()) < 3:
        return "⚠️ Please describe the incident in at least a short sentence.", "", "", None

    try:
        probs = classify_probabilities(text)
    except Exception as e:
        return f"❌ Classifier error: `{e}`", "", "", None

    r = assess(text, probs)

    if r.get("out_of_scope"):
        summary = ("### ⚠️ This does not look like a supply chain incident\n"
                   + "\n".join(f"- {w}" for w in r.get("why", [])))
        recs = "\n".join(f"- {x}" for x in r.get("recommendations", []))
        return summary, recs, "", probs

    category, level = r["category"], r.get("risk_level") or "Unknown"
    summary = (f"### Category: {category}\n"
               f"**Risk level:** {RISK_BADGE.get(level, level)}  \n"
               f"**Model confidence:** {r.get('confidence', 0):.0%}")
    if r.get("needs_review"):
        summary += ("\n\n> ⚠️ **Flagged for human review.** The model is unsure about this "
                    "description. Treat the result as uncertain and add details if you can "
                    "(what happened, which supplier/product, expected duration).")
    if r.get("why"):
        summary += "\n\n**Why this risk level**\n" + "\n".join(f"- {w}" for w in r["why"])

    recs = "\n".join(f"- {x}" for x in r.get("recommendations", []))
    recs += "\n\n_Decision-support suggestions, not automatic decisions._"

    context = ""
    if use_rag:
        if not RAG_READY:
            context = "_Document assistant not connected._"
        else:
            try:
                context = render_rag(rag_for_category(category),
                                     "No documented guidance found for this category.")
            except Exception as e:
                context = f"❌ RAG error: `{e}`"
    return summary, recs, context, probs


def run_rag(question):
    question = (question or "").strip()
    if not question:
        return "⚠️ Please type a question."
    try:
        res = ask_rag(question)
    except Exception as e:
        return f"❌ RAG error: `{e}`"
    return render_rag(res, "The documents do not contain a reliable answer to this question.")


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
with gr.Blocks(title="ChainWise AI") as demo:
    gr.Markdown("# ChainWise AI\n**Supply Chain Risk Management Assistant**")

    with gr.Tab("1. Incident Classification"):
        gr.Markdown("Describe a supply chain incident to identify its risk category, "
                    "risk level and possible mitigation actions.")
        with gr.Row():
            with gr.Column(scale=3):
                incident = gr.Textbox(lines=4, label="Incident description",
                                      placeholder="A key supplier has reported a production shutdown...")
                use_rag = gr.Checkbox(value=True, label="Add documented mitigation ideas (RAG)"
                                      + ("" if ON_ZEROGPU else " — can take up to ~1 min"))
                btn_cls = gr.Button("Analyse incident", variant="primary")
                gr.Examples(
                    examples=[
                        ["Our sole supplier of resin has filed for bankruptcy and stopped production."],
                        ["Our container shipment from Shanghai is delayed by 10 days due to port congestion."],
                        ["The central warehouse has insufficient stock to fulfil this week's orders."],
                        ["Customer demand for our product suddenly tripled after a viral campaign."],
                        ["Deliveries are proceeding normally and all suppliers confirmed on-time shipments."],
                    ],
                    inputs=incident,
                )
            with gr.Column(scale=2):
                scores_out = gr.Label(label="Category probabilities", num_top_classes=5)
        summary_out = gr.Markdown()
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Recommended actions")
                recs_out = gr.Markdown()
            with gr.Column():
                gr.Markdown("#### What the documents say")
                context_out = gr.Markdown()
        btn_cls.click(run_classification, [incident, use_rag],
                      [summary_out, recs_out, context_out, scores_out])

    with gr.Tab("2. Ask the Supply Chain Assistant"):
        gr.Markdown("Ask questions about supply chain risks and mitigation strategies. "
                    "Answers come only from 30 public reports (OECD, World Bank, UNCTAD, "
                    "European Commission…) and cite their sources. "
                    + ("_An answer usually takes a few seconds._" if ON_ZEROGPU
                       else "_An answer can take 20–60 seconds._"))
        question = gr.Textbox(lines=2, label="Question",
                              placeholder="What strategies can companies use to reduce transportation delays?")
        btn_rag = gr.Button("Ask", variant="primary")
        gr.Examples(
            examples=[
                ["What are common causes of transportation delays?"],
                ["How can companies reduce their dependency on a single supplier?"],
                ["What is supply chain resilience?"],
                ["Which supplier will experience a disruption next Monday?"],
            ],
            inputs=question,
        )
        answer_out = gr.Markdown()
        btn_rag.click(run_rag, question, answer_out)

    with gr.Accordion("About / module status", open=False):
        gr.Markdown(
            f"- **Classifier (Camille):** {CLASSIFIER_SOURCE}\n"
            f"- **Risk engine (Juliette):** {RULES_SOURCE}\n"
            f"- **RAG (Apolline):** {RAG_SOURCE}\n\n"
            "ChainWise AI is a decision-support prototype built for an ESSEC Business Data "
            "Science project. Outputs can be wrong and must be reviewed by a human."
        )

if __name__ == "__main__":
    # ssr_mode=False: on Hugging Face Spaces, Gradio's server-side rendering
    # sometimes leaves the page displayed but not clickable (buttons do nothing).
    demo.launch(ssr_mode=False)
