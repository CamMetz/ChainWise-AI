# ChainWise AI - RAG module

Document-grounded question answering with citations. Owner: Apolline.

## What it does

A user question goes through four steps:

1. **Scope check.** Questions asking to predict a specific future event (a named day, next week, an exact future price) are refused, because the knowledge base holds published reports and no real-time data.
2. **Retrieval.** The question is embedded with `BAAI/bge-small-en-v1.5` and the 5 closest passages are found in a FAISS index (cosine similarity).
3. **Threshold.** If even the best passage is below the calibrated similarity threshold (stored in `vector_index/config.json`), the system refuses instead of guessing.
4. **Generation.** `Qwen/Qwen2.5-1.5B-Instruct` writes the answer from the numbered passages only, cites them as [1], [2], and refuses when they do not contain the answer. Only the sources actually cited are returned.
5. **Citation fallback.** A 1.5B model often forgets the [n] marks despite the instructions. In that case each sentence of the answer is matched to the retrieved passage it is closest to (cosine similarity of the bge embeddings, minimum 0.65) and that passage number is added. The field `citation_mode` says whether the citations come from the model (`model`), from this matching (`automatic`) or could not be matched (`none`).

## Files

`rag.py` looks for `metadata/chunks.csv` and `vector_index/` first in `rag/`, then in `rag/rag_outputs/` (where the Colab outputs are stored in this repository), so `from rag.rag import ask_rag` works from the repository root without any path change.

| Path | Content |
|---|---|
| `metadata/documents.csv` | The 30 source documents: title, organisation, year, theme, licence, links |
| `build_kb.py` | Download, text extraction, cleaning, chunking, embeddings, FAISS index |
| `build_knowledge_base.ipynb` | Colab notebook that runs `build_kb.py` step by step and calibrates the threshold |
| `rag.py` | `ask_rag(question)` and `rag_for_category(category)` for the Gradio app |
| `metadata/chunks.csv` | Every passage with document, page and URL (created by the notebook) |
| `vector_index/index.faiss` | Search index (created by the notebook) |
| `vector_index/config.json` | Embedding model, chunk size, calibrated threshold (created by the notebook) |

The PDFs themselves are not stored in the repository (size and licences): `documents.csv` lists where to get each one, and the notebook downloads them.

## Use in the app (for Alix)

```python
from rag.rag import ask_rag, rag_for_category, format_sources

r = ask_rag("How can companies reduce their dependency on a single supplier?")
r["answer"]      # answer text with [1], [2] citation marks
r["sources"]     # list of dicts: n, title, organisation, year, page, url, score
r["refused"]     # True if the system declined to answer
r["reason"]      # why it refused (empty otherwise)
format_sources(r["sources"])   # ready-to-display text, one source per line

# After the classifier: documented mitigation ideas for the predicted category
rag_for_category("Transportation Delay")
```

Settings through environment variables (no code change needed on Hugging Face Spaces):

| Variable | Default | Use |
|---|---|---|
| `RAG_LLM_BACKEND` | `local` | `local` runs the model inside the Space; `hf_api` calls the Hugging Face Inference API |
| `RAG_LLM_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Any instruct model with a chat template |
| `HF_TOKEN` | none | Needed only with `hf_api` (store it as a Space secret) |
| `RAG_TOP_K` | `5` | Number of passages given to the model |

On the free CPU Space the local model takes roughly 20 to 60 seconds per answer. A GPU Space or the API backend is faster.

## Rebuild the knowledge base

Open `build_knowledge_base.ipynb` in Google Colab (T4 GPU runtime) and run all cells. The notebook downloads the PDFs (a few must be downloaded by hand, the notebook lists them), rebuilds `chunks.csv`, `index.faiss` and `config.json`, and saves a small test file.

## Design choices

- **Chunks of 300 words with 60 words of overlap**, never crossing a page, so every citation points to an exact page.
- **bge-small-en-v1.5 rather than all-MiniLM-L6-v2**: MiniLM truncates input at 256 tokens, which would silently cut 300-word passages; bge-small accepts 512 tokens with the same vector size (384).
- **Refusal threshold calibrated on separate questions**, never on the evaluation set, to keep the evaluation independent.
- **Three refusal layers** (scope rule, similarity threshold, instruction to the LLM), because a small language model alone does not refuse reliably.

## Sources (30 documents)

| ID | Document | Theme | Licence |
|---|---|---|---|
| D01 | OECD (2025). *OECD Supply Chain Resilience Review: Navigating Risks* | Supply chain risk management | CC BY 4.0 |
| D02 | OECD (2021). *Global value chains: Efficiency and risks in the context of COVID-19* | Supply chain risk management | OECD terms (free access; cite source) |
| D03 | World Bank (2020). *World Development Report 2020: Trading for Development in the Age of Global Value Chains* | Supply chain risk management | CC BY 3.0 IGO |
| D04 | The White House (United States) (2021). *Building Resilient Supply Chains, Revitalizing American Manufacturing, and Fostering Broad-Based Growth (100-Day Reviews)* | Supply chain risk management | US Government work (public domain) |
| D05 | The White House (United States) (2022). *Executive Order on America's Supply Chains: A Year of Action and Progress (Capstone Report)* | Supply chain risk management | US Government work (public domain) |
| D06 | The White House (United States) (2024). *2021-2024 Quadrennial Supply Chain Review* | Supply chain risk management | US Government work (public domain) |
| D07 | The White House (United States) (2023). *Report Card: Two Years of Building Stronger Supply Chains and a More Resilient Economy* | Supply chain risk management | US Government work (public domain) |
| D08 | Bank for International Settlements (2022). *Global supply chain disruptions: evolution, impact, outlook (BIS Bulletin No 61)* | Supply chain risk management | © BIS (excerpts may be reproduced with source) |
| D09 | World Bank (2023). *Connecting to Compete 2023: Trade Logistics in an Uncertain Global Economy (Logistics Performance Index)* | Transportation & logistics | CC BY-NC 3.0 IGO |
| D10 | UNCTAD (2024). *Review of Maritime Transport 2024: Navigating maritime chokepoints* | Transportation & logistics | CC BY 3.0 IGO |
| D11 | UNCTAD (2025). *Review of Maritime Transport 2025: Staying the course in turbulent waters* | Transportation & logistics | CC BY 3.0 IGO |
| D12 | US Department of Transportation (2022). *Supply Chain Assessment of the Transportation Industrial Base: Freight and Logistics* | Transportation & logistics | US Government work (public domain) |
| D13 | European Commission (2022). *A contingency plan for transport (COM(2022) 211)* | Transportation & logistics | EU reuse policy (Decision 2011/833/EU) |
| D14 | US Government Accountability Office (2024). *Maritime shipping: shipper challenges during the pandemic and the Federal Maritime Commission (GAO-24-106368)* | Transportation & logistics | US Government work (public domain) |
| D15 | US Government Accountability Office (2023). *Supply Chain: Updated Freight Handbook Could Enhance Stakeholder Decision-Making (GAO-23-106072)* | Transportation & logistics | US Government work (public domain) |
| D16 | NIST (2024). *Cybersecurity Supply Chain Risk Management Practices for Systems and Organizations (NIST SP 800-161r1-upd1)* | Supplier risk | US Government work (public domain) |
| D17 | CISA - ICT SCRM Task Force (2021). *Vendor Supply Chain Risk Management (SCRM) Template* | Supplier risk | US Government work (public domain) |
| D18 | CISA - ICT SCRM Task Force (2021). *Operationalizing the Vendor Supply Chain Risk Management Template for Small and Medium-Sized Businesses* | Supplier risk | US Government work (public domain) |
| D19 | European Commission (2021). *Strategic dependencies and capacities (SWD(2021) 352)* | Supplier risk | EU reuse policy (Decision 2011/833/EU) |
| D20 | European Commission (2022). *EU strategic dependencies and capacities: second stage of in-depth reviews (SWD(2022) 41)* | Supplier risk | EU reuse policy (Decision 2011/833/EU) |
| D21 | FEMA (2019). *Supply Chain Resilience Guide* | Supply chain resilience | US Government work (public domain) |
| D22 | US EPA (2022). *Supply Chain Resilience: Guide for Water and Wastewater Utilities* | Supply chain resilience | US Government work (public domain) |
| D23 | Moreno-Baca et al. (Logistics journal - MDPI) (2025). *The Bullwhip Effect and Ripple Effect with Respect to Supply Chain Resilience: Challenges and Opportunities* | Supply chain resilience | CC BY 4.0 |
| D24 | AlShawabkeh et al. (Logistics journal - MDPI) (2026). *Safety Stock Positioning for Resilient Multi-Echelon Supply Chains Under Single and Compound Disruptions* | Supply chain resilience | CC BY 4.0 |
| D25 | US Food and Drug Administration (2019). *Drug Shortages: Root Causes and Potential Solutions* | Inventory & demand management | US Government work (public domain) |
| D26 | US Government Accountability Office (2025). *Drug Shortages: HHS Should Implement a Mechanism to Coordinate Its Activities (GAO-25-107110)* | Inventory & demand management | US Government work (public domain) |
| D27 | Demiray Kırmızı et al. (Systems journal - MDPI) (2024). *Enhancing Inventory Management through Safety-Stock Strategies - A Case Study* | Inventory & demand management | CC BY |
| D28 | Wang & Disney (European Journal of Operational Research) (2016). *The bullwhip effect: Progress, trends and directions* | Inventory & demand management | CC BY 4.0 |
| D29 | Mathematics journal - MDPI (2025). *Supply Chain Management in Times of Supply Disruption Risk and Consumer Panic Buying: A Systematic Review* | Inventory & demand management | CC BY 4.0 |
| D30 | Bank for International Settlements (2021). *Bottlenecks: causes and macroeconomic implications (BIS Bulletin No 48)* | Inventory & demand management | © BIS (excerpts may be reproduced with source) |

## Limitations

- The knowledge base is a fixed set of 30 English-language reports and articles (2016 to 2026). It contains no real-time data and no company-specific information.
- Several sources are written from a US or EU public-policy point of view, and some (NIST, CISA) focus on cyber and ICT supplier risk.
- Retrieval works on meaning, not on exact figures: a question about a precise number may retrieve the right report but the wrong page.
- The similarity threshold was calibrated on a small set of questions; it separates clearly off-topic questions well but cannot detect every on-topic question that the documents do not answer. That case relies on the language model's instruction to refuse.
- The scope rule refuses any question about a specific future date, including legitimate questions about published forecasts.
- A 1.5B-parameter model can still paraphrase loosely or attach a citation to the wrong passage; answers should be checked against the cited pages.
- BIS and older OECD documents are free to read but not under an open licence; they are used for retrieval and short cited excerpts only.
