# <span style="color: #2563eb;">📚 RAG — The Complete Guide (Parts 1–8)</span>

Retrieval-Augmented Generation, explained end-to-end with diagrams, tradeoffs, and the gossip.

## 🔵 <span style="color: #2563eb;">Table of Contents</span>

1. [What is RAG?](#section-1)
2. [Embeddings](#section-2)
3. [Vector Databases](#section-3)
4. [HNSW, IVF & PQ — Deep Dive](#section-4)
5. [One Query Through All Three Tricks](#section-5)
6. [Chunking](#section-6)
7. [Chunking Decision Tree](#section-7)
8. [Reranking](#section-8)
9. [Generation](#section-9)
10. [Evaluation](#section-10)
11. [Master Diagram (Full Pipeline)](#section-11)
12. [The Build Order (How to Actually Build It)](#section-12)
13. [Quick Reference — The Whole Thing in 12 Lines](#section-13)
14. [How to Convert This to PDF](#section-14)

<a id="section-1"></a>

## 🔵 <span style="color: #2563eb;">1. What is RAG?</span>

RAG (Retrieval-Augmented Generation) solves the problem of LLMs hallucinating about your data.

The LLM knows everything except your stuff. When you ask "what's our refund policy?", it makes something up — confidently.

RAG gives the LLM a private investigator that runs to the filing cabinet before it answers:

```text
You ask a question
    → Retriever digs through YOUR documents
    → Pulls out the most relevant pages
    → Hands them to the LLM
    → LLM answers using ONLY what it was given
    → You get an answer grounded in YOUR stuff
```

The LLM stops guessing and starts citing receipts.

<a id="section-2"></a>

## 🔵 <span style="color: #2563eb;">2. Embeddings</span>

**<span style="color: #d97706;">The problem:</span>** Computers can't read. They see numbers. So how do they find the right document?

**<span style="color: #059669;">The solution:</span>** Embeddings — turning any piece of text into a list of numbers (a GPS coordinate for meaning).

```text
"How do I get my money back?"     → [0.2, -0.8, 0.4, ...]
"Refund policy for customers"     → [0.19, -0.79, 0.41, ...]   ← close!
"How to bake sourdough bread"     → [0.9, 0.3, -0.6, ...]      ← far away
```

**The magic:** Texts with similar meaning get similar numbers. The computer doesn't need to understand English — it just checks who's standing next to whom in number-space.

**<span style="color: #7c3aed;">Why this matters:</span>** You can find documents by meaning, not keywords. Ask "how do I get my money back?" and it finds "Refund Policy" — even though you never said "refund."

Embedding = meaning, turned into coordinates. Similar meaning → nearby numbers.

<a id="section-3"></a>

## 🔵 <span style="color: #2563eb;">3. Vector Databases</span>

**<span style="color: #d97706;">The problem:</span>** You have 200,000 chunks. Each is a list of 1,536 numbers. Where do you store them, and how do you search them fast?

**The naive approach (brute force):** Compare your query to all 200,000 vectors. Works, but slow — like finding your friend in a stadium by walking up to every person.

**<span style="color: #059669;">The solution:</span>** Vector Databases — they organize vectors so you can find "who's nearby" in milliseconds, even with millions of chunks.

**Popular options:** Pinecone, Weaviate, Qdrant, Milvus, Chroma, pgvector, FAISS

**<span style="color: #d97706;">The key tradeoff:</span>** Vector DBs don't always find the actual closest match. They find a really good guess (95–99% as good) — but way faster. A 99%-as-good match in 10ms beats a perfect match in 3 seconds every time.

<a id="section-4"></a>

## 🔵 <span style="color: #2563eb;">4. HNSW, IVF & PQ — Deep Dive</span>

All three tricks share one principle: don't look everywhere — look in a smart subset — accept a tiny chance of missing the true best match.

### <span style="color: #2563eb;">IVF — "The Neighborhood Map"</span>

Cluster all vectors into groups (e.g., 1,000 neighborhoods), each with a center.

At search time: compare query to the 1,000 centers only → find the closest few → search only inside those clusters.

**<span style="color: #059669;">Result:</span>** 1,000,000 comparisons → ~5,000. 200x skip.

**The knob:** nprobe — how many neighborhoods to check. Higher = more accurate, slower.

**<span style="color: #d97706;">The catch:</span>** If the answer is on a cluster border, you might miss it.

### <span style="color: #2563eb;">HNSW — "The Highway System"</span>

Builds a multi-layer graph where every vector points to its nearest neighbors:

```text
Layer 3 (top):     ●  ·  ●  ·  ·  ·  ●          ← few vectors, HUGE leaps
Layer 2:        ●  ·  ●  ·  ●  ·  ●  ·  ●        ← medium leaps
Layer 1:     ● · ● · ● · ● · ● · ● · ● · ●       ← small leaps
Layer 0:  ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●       ← ALL vectors, fine steps
```

Search: Start at top layer → hop to closest neighbor → drop down a layer → repeat → land on answer.

**<span style="color: #059669;">Result:</span>** ~20–30 hops instead of 1,000,000 comparisons. Like driving: highway → main road → side street → front door.

**<span style="color: #d97706;">The catch:</span>** Greedy walk — it never backtracks. Can get stuck in a local dip.

### <span style="color: #2563eb;">PQ — "The Memory Diet"</span>

**<span style="color: #d97706;">The problem:</span>** One vector = 1,536 floats = ~6 KB. A million vectors = ~6 GB. Too much RAM.

**The trick:** Chop each vector into 96 sub-vectors. For each slot, precompute 256 "representative" templates. Snap each sub-vector to its nearest template → store 1 byte per slot.

**<span style="color: #059669;">Result:</span>** 6 KB → 96 bytes. 64x smaller.

**<span style="color: #d97706;">The catch:</span>** You lose precision. Vectors are now "close-enough copies."

Why it's usually paired with IVF: IVF picks the neighborhood, PQ makes each house cheap to store. IVF-PQ — the classic combo.

### <span style="color: #2563eb;">Summary Table</span>

| Trick | Problem it solves | Core move | Misses because… |
| --- | --- | --- | --- |
| IVF | Too many comparisons | Search only nearest clusters | Answer near a cluster border |
| HNSW | Too many comparisons | Hop a multi-layer graph | Greedy walk gets stuck |
| PQ | Too much memory | Compress vectors to bytes | Snapped to "close enough" template |

IVF & HNSW compete on search strategy (usually pick one).

PQ is orthogonal — stacks on top of either to save memory.

<a id="section-5"></a>

## 🔵 <span style="color: #2563eb;">5. One Query Through All Three Tricks</span>

Let's follow one question through an HNSW + PQ index with 1,000,000 chunks:

### <span style="color: #2563eb;">Step 0 — The stage is set (offline)</span>

HNSW graph built across all million vectors (4 layers)

Every vector at Layer 0 stored as 96 compressed bytes (PQ)

### <span style="color: #2563eb;">Step 1 — Enter at the top</span>

Start at Layer 3 entry point. Compare query to its ~3 neighbors. Hop to closest. ~3 comparisons.

### <span style="color: #2563eb;">Step 2 — Drop to Layer 2</span>

Greedy hop among ~100 vectors until nothing is closer. ~5 hops.

### <span style="color: #2563eb;">Step 3 — Layer 1, then Layer 0</span>

~8 hops at Layer 1, ~15 at Layer 0. Now have ~40 candidates.

Total: ~31 comparisons out of 1,000,000.

### <span style="color: #2563eb;">Step 4 — PQ makes comparisons cheap</span>

Each comparison uses 96-byte compressed vectors instead of 6 KB floats. ~16x cheaper per comparison.

### <span style="color: #2563eb;">Step 5 — Rerank & answer</span>

Take top ~20 from PQ → recompute exact distances → take top 5 → stuff into LLM prompt → answer.

**<span style="color: #7c3aed;">The takeaway:</span>** HNSW tells us where to look, PQ makes looking cheap. Nobody actually searches everything — the skill is in skipping well.

<a id="section-6"></a>

## 🟣 <span style="color: #7c3aed;">6. Chunking</span>

The single biggest reason RAG systems fail is NOT the model or the vector DB — it's how you cut up documents.

### <span style="color: #7c3aed;">Why we chop</span>

- LLMs can't read 40 pages per question (too expensive, too slow)

- Vector DBs need small, meaning-dense chunks (a 40-page embedding is useless as a precise coordinate)

### <span style="color: #7c3aed;">The suspects (approaches and their crimes)</span>

- 🚩 Fixed-size chunking — chop every N tokens. Slices sentences in half. "within 30" and "days of delivery" end up in different chunks. Neither retrieves correctly.

- 🚩 Overlap band-aid — repeat boundary tokens. Fixes the slice but doubles storage/search cost. Use sparingly (10–20%).

- 🏆 Structure-aware chunking — split at headings → paragraphs → sentences. Never split mid-idea. The boring winner.

- 💅 Semantic chunking — split where topic shifts. Fancy, expensive, not reliably better.

- 🏆 Small-to-big — index small chunks (precise retrieval), return the bigger parent section (full context). Best of both.

- 🏆 Atomic tables/code — never chop mid-row or mid-function. Keep headers/signatures with every slice. Non-negotiable.

### <span style="color: #7c3aed;">The one rule</span>

> Never split in the middle of an idea. A chunk should be a complete thought.

<a id="section-7"></a>

## 🟣 <span style="color: #7c3aed;">7. Chunking Decision Tree</span>

```text
START: What kind of document is it?
│
├─ Does it have STRUCTURE? (headings, sections, paragraphs)
│  └─ YES → Structure-aware split FIRST.
│           • Split at headings → sections
│           • If section too big, split at paragraphs
│           • If paragraph too big, split at sentences
│           • 10–20% overlap ONLY at sentence level
│           → Apply Small-to-Big (index small, return section)
│
├─ Does it contain TABLES?
│  └─ YES → Treat each table as ATOMIC.
│           • Never split mid-row
│           • Always repeat header row in every slice
│           • Or: one row per chunk with header inlined
│
├─ Does it contain CODE?
│  └─ YES → Split at FUNCTION/CLASS boundaries only.
│           • Keep signature + docstring with body
│           • Never slice mid-function
│
└─ Is it a PDF?
   └─ YES → Layout-aware parser.
            • Strip headers/footers/page numbers
            • Keep page + section as metadata
            • Tables → atomic rules above
```

### <span style="color: #7c3aed;">The four settings that matter</span>

| Knob | What it does | Default |
| --- | --- | --- |
| max_chunk_size | Hard upper limit (tokens) | 200–500 tokens |
| overlap | Repeat boundary tokens | 10–20%, sentence-level only |
| min_chunk_size | Merge tiny orphans | ~50 tokens |
| metadata | Attach title, section, page, source | Always |

**<span style="color: #059669;">Pro tip:</span>** Prepend the section heading to every chunk before embedding. "Refund Policy > 30-day window: All purchases..." — massively improves retrieval.

### <span style="color: #7c3aed;">The self-test</span>

**For any chunking strategy, ask:**

- Is each chunk a complete thought? (Read it cold — does it make sense alone?)

- Does each chunk name its own topic?

- Do tables/code survive intact?

- Are there junk chunks? (menus, footers, "Page 12 of 40")

- Any chunks massively bigger than others?

If a random chunk passes all five, your chunking is good.

<a id="section-8"></a>

## 🟣 <span style="color: #7c3aed;">8. Reranking</span>

**<span style="color: #d97706;">The scandal:</span>** Your retriever is lying to you. Not maliciously — but every step (HNSW, IVF, PQ, chunking) made approximate decisions to be fast. "Close enough." "Skip that neighborhood." Then you hand those guesses to the LLM as gospel.

**<span style="color: #059669;">The fix:</span>** A reranker — a different kind of model doing a different job.

### <span style="color: #7c3aed;">The two-stage hiring process</span>

**Stage 1 — The recruiter (retriever): Gets 10,000 résumés, skims 30 in seconds.** Fast, a bit sloppy. That's your vector search.

**Stage 2 — The hiring manager (reranker): Takes those 30, reads each carefully against the job description.** Picks the top 5. That's your reranker.

> The retriever skims. The reranker reads.

### <span style="color: #7c3aed;">Why they're different models</span>

Retriever (bi-encoder): Embeds query alone and document alone — separately. Fast because document vectors are precomputed offline. But query and document never look at each other. Like judging a date by two Tinder profiles — separately.

Reranker (cross-encoder): Takes query AND document together as one input, outputs a relevance score. The model reads them in each other's presence. That's why it's better.

### <span style="color: #7c3aed;">Why you can't rerank everything</span>

Cross-encoder must run a full forward pass per (query, doc) pair. Reranking 1,000,000 docs = 1,000,000 model calls per query. Seconds to minutes. Users riot.

**The architecture:**

```text
1. RETRIEVE (bi-encoder + ANN)   1,000,000 → ~100   [fast, fuzzy]
2. RERANK   (cross-encoder)         ~100 → ~10     [slow, sharp]
3. GENERATE (LLM)                   ~10 → answer   [expensive]
```

### <span style="color: #7c3aed;">When reranking doesn't save you</span>

If the right chunk isn't in the shortlist, the reranker never sees it. Fix recall first.

- It adds latency (~50–200ms).

- It adds a model + cost.

- It scores relevance, not truth. A relevant-but-outdated doc still ranks top.

<a id="section-9"></a>

## 🟣 <span style="color: #7c3aed;">9. Generation</span>

The most expensive, most powerful, and easiest-to-sabotage part of the stack. You can have perfect retrieval and still get garbage answers — because of how you write the prompt.

### <span style="color: #7c3aed;">The 5 failure modes</span>

#### <span style="color: #dc2626;">🚩 No grounding instruction — LLM happily ignores context and answers from pretraining.</span>

**<span style="color: #059669;">Fix:</span>**

"Answer ONLY using the provided context. If the context does not contain the answer, say 'I don't have enough information to answer that' — do not guess or use outside knowledge."

#### <span style="color: #dc2626;">🚩 Unlabeled chunks — no citations possible, no conflict resolution.</span>

**<span style="color: #059669;">Fix:</span>** Label every chunk [1] (source: Refund Policy, p.3) ... and instruct the LLM to cite with [n] markers.

#### <span style="color: #dc2626;">🚩 Lost in the middle — models pay more attention to the beginning and end of context, less to the middle. The best chunk buried at position 11 might get ignored.</span>

**<span style="color: #059669;">Fixes:</span>**

- Keep context short (3–5 chunks, not 20)

- Put the best chunk first or last

- Drop low-relevance chunks

- Put the user's question near the END of the prompt

#### <span style="color: #dc2626;">🚩 Unstructured prompt — LLM doesn't know its role, rules, or style.</span>

**<span style="color: #059669;">Fix:</span>** System prompt with role, grounding contract, citation rule, style, refusal behavior.

#### <span style="color: #dc2626;">🚩 Silent hallucination — LLM blends its priors with context, mislabels which is which. Says "30 days" (from pretraining) while citing a chunk that says "14 days."</span>

**<span style="color: #059669;">Fixes:</span>**

- Strong grounding contract

- Ask for quotes first: "First quote the relevant sentences, then answer"

- Require citation for every claim

- Log every answer with its retrieved chunks for audit

### <span style="color: #7c3aed;">The production prompt shape</span>

```text
[SYSTEM]
You are a support assistant for Acme Corp.
Answer ONLY using the context below. Do NOT use outside knowledge.
If the context does not contain the answer, say:
"I don't have enough information to answer that."
Cite every claim with [n] markers.

[CONTEXT]
[1] (Refund Policy, p.3) All purchases within 30 days of delivery
    may be returned for a full refund. Digital goods are final sale.
[2] (Shipping FAQ, p.7) Standard delivery takes 5–7 business days.
[3] (Terms of Service, p.12) Refunds are processed within 5 business
    days of return receipt.

[USER]
How do I get a refund, and how long does it take?
```

**<span style="color: #7c3aed;">The one truth:</span>** Generation is not "just call the LLM." The prompt is engineering, the labels are engineering, the ordering is engineering. Write the contract. Enforce the contract. Cite the sources. Keep it short.

<a id="section-10"></a>

## 🟢 <span style="color: #059669;">10. Evaluation</span>

Almost nobody measures their RAG system. They tweak the prompt, try 3 questions, go "eh, looks better," and ship it. Then users complain and they have no idea which box in the diagram broke.

RAG can fail in exactly two places:

- Retrieval: Did we FIND the right chunks?

- Generation: Did the LLM USE them correctly?

Every RAG failure is one of these two. Measure them separately or you'll fix the wrong box.

### <span style="color: #059669;">Scoreboard #1: Retrieval quality</span>

| Metric | Question | Meaning |
| --- | --- | --- |
| Recall@k | In the top k chunks, did we get the right one? | The most important metric in RAG. Below 0.85 → stop tuning prompts, fix chunking. |
| Precision@k | Of the top k, how many were relevant? | Junk chunks compete with the good one (lost-in-middle). |

Recall = "did we catch the fish?" Precision = "how much seaweed came with it?"
Recall is king. A missed chunk is unrecoverable. Extra chunks are annoying but survivable.

**Test set example:**

```json
[
  {"question": "How do I get a refund?", "correct_chunk": "refund-policy-p3-c2"},
  {"question": "What's the shipping time?", "correct_chunk": "shipping-faq-p7-c1"}
]
```

**How to get a test set:**

- Hand-label ~50–100 questions (slow, gold).

- Generate with an LLM: feed chunks → ask "what question does this answer?" → auto-generate 200 pairs (fast, synthetic).

Even 50 hand-written questions beats a year of "it feels okay."

### <span style="color: #059669;">Scoreboard #2: Generation quality (LLM-as-judge)</span>

| Metric | Question | Low score means |
| --- | --- | --- |
| Faithfulness | Is every claim supported by the context? | Hallucination — LLM added stuff |
| Answer relevance | Does the answer address the question? | Evasive / off-topic |
| Context relevance | Is the context relevant to the question? | Retrieval failure |

Faithfulness is the killer one. It catches silent hallucinations — "30 days" cited from a chunk that says "14 days."

**<span style="color: #d97706;">LLM-as-judge caveats:</span>**

- Can be lenient (says YES to subtly wrong answers)

- Has biases (prefers longer answers, own-model answers)

- Costs money

**<span style="color: #059669;">Fix:</span>** use a different model than your generator, pin the judge version, spot-check 10% by hand

Frameworks: RAGAS (start here), TruLens, DeepEval, LangSmith. All implement the same idea: "run pipeline on test set → score against expected." The framework is easy. The test set is the hard part.

### <span style="color: #059669;">The four-number dashboard</span>

| # | Metric | Catches | Target |
| --- | --- | --- | --- |
| 1 | Recall@5 | Did we find the right chunk? | > 0.85 |
| 2 | Faithfulness | Did the LLM make stuff up? | > 0.95 |
| 3 | Answer relevance | Did it answer the question? | > 0.90 |
| 4 | Latency (p95) | Is it too slow? | < 2s |

Recall first, faithfulness second, everything else third.

### <span style="color: #059669;">The eval workflow (the discipline)</span>

```text
1. Build a test set (50–100 Q&A pairs)          ← the expensive part
2. Run current pipeline on all of them
3. Score: recall@5, faithfulness, relevance
4. Change ONE thing (chunking OR prompt OR reranker)
5. Re-run. Did the numbers go up?
6. If yes, keep it. If no, revert.            ← the discipline
7. Repeat forever.
```

Change ONE thing at a time. Change five, see numbers go up, and you have no idea which one helped. That's not engineering — it's superstition.

### <span style="color: #059669;">The failure-mode decoder</span>

| Dashboard symptom | It means | Go fix |
| --- | --- | --- |
| Recall@5 low | Retrieval can't find right chunks | Chunking, embeddings, ANN params |
| Recall fine, faithfulness low | LLM hallucinating despite good context | Grounding prompt, citations |
| Faithfulness fine, relevance low | Accurate but evasive | Answer style, question-at-end |
| Everything fine, latency high | Funnel too slow | Smaller reranker, faster ANN, cache |
| Everything fine, cost high | Too many chunks / calls | Fewer chunks, cheaper models |

This table is the whole point of evaluation. Without it, you debug blind. With it, every problem has an address.

<a id="section-11"></a>

## 🟢 <span style="color: #059669;">11. Master Diagram (Full Pipeline)</span>

THE FULL PIPELINE

```text
═══════════════════════════════════════════════════════════════════════════
  PHASE A — INDEXING  (done ONCE, offline, when docs change)
═══════════════════════════════════════════════════════════════════════════

  Your documents (PDFs, wiki, code, tables, Slack...)
        │
        ▼
  ┌─────────────────────────┐
  │ 1. INGEST & CLEAN       │  strip headers/footers/page numbers,
  │    (parse + clean)      │  normalize, keep structure
  └───────────┬─────────────┘
              │
              ▼
  ┌─────────────────────────┐
  │ 2. CHUNK                │  split at natural boundaries:
  │                         │  headings → paragraphs → sentences.
  │                         │  Tables/code ATOMIC. Attach metadata.
  └───────────┬─────────────┘
              │  chunks (200–500 tokens each)
              ▼
  ┌─────────────────────────┐
  │ 3. EMBED                │  bi-encoder turns each chunk
  │                         │  into a vector = "GPS for meaning"
  └───────────┬─────────────┘
              │  vectors (e.g. 1,536 numbers each)
              ▼
  ┌─────────────────────────┐
  │ 4. STORE                │  vector DB + ANN index
  │                         │  HNSW / IVF (routing) + PQ (compression)
  └───────────┬─────────────┘
              │
              ▼
        ┌───────────┐
        │  INDEXED  │   (ready to answer queries)
        └───────────┘

═══════════════════════════════════════════════════════════════════════════
  PHASE B — QUERYING  (per question, at runtime)
═══════════════════════════════════════════════════════════════════════════

  User question  ──────────────────────────────┐
        │                                      │
        ▼                                      │
  ┌─────────────────────────┐                  │
  │ 5. EMBED THE QUERY      │  same bi-encoder │
  └───────────┬─────────────┘                  │
              │                                │
              ▼                                │
  ┌─────────────────────────┐                  │
  │ 6. RETRIEVE (shortlist) │  1,000,000 → ~100│
  │                         │  fast, approximate
  └───────────┬─────────────┘                  │
              │  ~100 candidate chunks         │
              ▼                                │
  ┌─────────────────────────┐                  │
  │ 7. RERANK               │  ~100 → ~10      │
  │                         │  cross-encoder reads
  │                         │  query+doc TOGETHER
  └───────────┬─────────────┘                  │
              │  top 3–5 chunks                │
              ▼                                │
  ┌─────────────────────────┐                  │
  │ 8. BUILD PROMPT ("stuff")│ ◄───────────────┘
  │                         │  question re-inserted at END
  │   • system role         │
  │   • grounding contract  │  "answer ONLY from context"
  │   • labeled chunks [n]  │
  │   • citation rule       │
  └───────────┬─────────────┘
              │
              ▼
  ┌─────────────────────────┐
  │ 9. GENERATE (LLM)       │  grounded answer + [n] citations
  └───────────┬─────────────┘
              │
              ▼
        ┌───────────┐
        │  ANSWER   │  + source citations, auditable
        └───────────┘
              │
              ▼
  ┌─────────────────────────┐
  │ 10. LOG & EVALUATE      │  save query + retrieved chunks + answer
  └─────────────────────────┘
```

### <span style="color: #059669;">The three movements (mental hooks)</span>

#### <span style="color: #059669;">Movement 1 — The Filing Cabinet (Phase A, steps 1–4)</span>

Turn my docs into searchable meaning-coordinates, stored so a million can be searched in milliseconds.

#### <span style="color: #059669;">Movement 2 — The Funnel (Phase B, steps 5–7)</span>

Question in → cheap-and-loose narrows 1M → ~100 → expensive-and-sharp refines → ~10.

#### <span style="color: #059669;">Movement 3 — The Contract (Phase B, steps 8–10)</span>

Stuff the shortlist into a strict prompt, force grounding + citations, log everything for audit.

### <span style="color: #059669;">The redraw test</span>

**Close this file. On paper, draw:**

- Phase A: docs → clean → chunk → embed → store (5 boxes)

- Phase B: query → embed → retrieve → rerank → prompt → LLM → log (7 boxes)

- Write "1M → ~100 → ~10 → answer" under the funnel

- Write "ONLY from context" under the prompt box

If you can draw that from memory, you know RAG end-to-end.

<a id="section-12"></a>

## 🟢 <span style="color: #059669;">12. The Build Order (How to Actually Build It)</span>

**<span style="color: #7c3aed;">The golden rule:</span>** naive first, fancy never (until forced).

Build the dumbest possible version first, measure it, and only add complexity when the eval numbers force you to. Every added component is a bug you now own.

### <span style="color: #059669;">The 8-stage build order</span>

| Stage | Build | Ends with | Measure |
| --- | --- | --- | --- |
| 1 | Dumbest RAG (fixed chunks, brute force, basic prompt) | A working answer | 20 questions by hand |
| 2 | Test set (50–100 Q&A pairs) | A scoreboard | Recall@5 |
| 3 | Structure-aware chunking + metadata | Big recall jump | Recall@5 |
| 4 | Real vector DB, full corpus | Realistic scale | Recall@5 + latency |
| 5 | Cross-encoder reranker | Better precision | Faithfulness + relevance |
| 6 | Hardened generation prompt | Grounded answers | Faithfulness + relevance |
| 7 | Automated eval dashboard | A system, not a demo | All four numbers |
| 8 | Fancy tuning (optional) | Marginal gains | Whatever improves |

### <span style="color: #059669;">Stage-by-stage detail</span>

**Stage 1 — Dumbest possible RAG.** 20–50 docs, fixed-size chunking (500 tokens, 50 overlap), cheap embedding model, brute-force search, top 3 chunks, basic grounding prompt. Skip: rerankers, HNSW, PQ, eval framework. You can now ask questions and get mediocre grounded answers. That's correct.

**Stage 2 — Build the test set.** 50–100 (question, correct_chunk_id) pairs (30 hand-written, 70 LLM-generated). Measure: Recall@5. This file makes every later decision rational instead of vibes.

**Stage 3 — Fix chunking.** Structure-aware splitting, atomic tables/code, prepend section headings, metadata. Measure: Recall@5. Usually jumps 15–30%. The biggest quality lever, and the least sexy.

**Stage 4 — Scale to full corpus.** Real vector DB (pgvector, chromadb, qdrant, pinecone), all documents. Measure: Recall@5 + latency (p95 < 2s). Watch what breaks.

**Stage 5 — Add reranker.** Retrieve top 50–100, cross-encoder rerank to top 5. Measure: Faithfulness + relevance. Latency rises ~50–200ms. Only now — rerankers can't fix bad recall.

**Stage 6 — Harden the prompt.** Full grounding contract, labeled chunks with citations, question at the end, fewer better chunks. Measure: Faithfulness (target > 0.95) + relevance.

**Stage 7 — Automate the eval.** Script that runs the test set and scores all four metrics after every change. This is the moment a demo becomes a system.

**Stage 8 — Fancy tuning (optional).** HNSW/IVF/PQ tuning, small-to-big, semantic chunking, hybrid search, query rewriting, caching, smaller LLM. Add one, run eval, keep only if numbers improve.

### <span style="color: #059669;">The three rules</span>

**<span style="color: #7c3aed;">Rule 1:</span>** Naive first, fancy never (until forced). Every added component is a bug you now own. Add complexity only when a red number demands it.

**<span style="color: #7c3aed;">Rule 2:</span>** Fix recall before precision. Chunking & retrieval before reranking before prompt tuning. You can't polish what isn't there.

**<span style="color: #7c3aed;">Rule 3:</span>** Measure before and after every change. The test set makes every later decision rational. No test set → no idea → no shipping.

### <span style="color: #059669;">The 20-line version</span>

```text
1. Dumbest RAG. Fixed chunks, brute force, basic prompt.
2. Build a test set. 50 questions. Measure recall@5.
3. Fix chunking. Structure-aware. Measure again. (Biggest jump.)
4. Real vector DB + full corpus. Measure latency.
5. Add reranker. Measure faithfulness.
6. Harden the prompt. Grounding + citations. Measure.
7. Automate the eval. Run after every change.
8. Only now tune HNSW/rerankers/chunking variants. Keep only what improves the numbers.
```

**<span style="color: #7c3aed;">The one truth:</span>** RAG is not a model problem. It's a pipeline problem. The order in which you build and measure the pipeline determines whether you ship a working system or drown in a beautiful diagram.

<a id="section-13"></a>

## 🟢 <span style="color: #059669;">13. Quick Reference — The Whole Thing in 12 Lines</span>

1. Embeddings turn meaning into coordinates. Similar meaning = nearby numbers.

2. Vector DBs organize coordinates so you can search millions in milliseconds.

3. HNSW/IVF skip most of the search space; PQ compresses vectors to save memory.

4. Chunking is the #1 quality lever. Split at natural boundaries. Never mid-idea.

5. Tables and code are atomic. Keep headers/signatures with every slice.

6. Small-to-big: index small chunks, return the parent section.

7. Reranking = a cross-encoder reads query+doc together to sharpen the shortlist.

8. The funnel: cheap retrieve (1M→100) → sharp rerank (100→10) → careful generate (10→answer).

9. Generation is engineering: grounding contract + labeled chunks + question at the end.

10. Retrieval failures ≠ generation failures. Measure them separately.

11. Recall@5 > 0.85, Faithfulness > 0.95. Below that, fix that box before anything else.

12. Build naive first, add complexity only when the numbers demand it. Log everything.

<a id="section-14"></a>

## 🟢 <span style="color: #059669;">14. How to Convert This to PDF</span>

### <span style="color: #059669;">Easiest — online</span>

- Copy all the content above into a .md file.

- Go to md-to-pdf or Markdown to PDF and upload/paste.

- Download the PDF. Done.

### <span style="color: #059669;">Local — VS Code</span>

- Save as RAG-GUIDE.md.

- Install the Markdown PDF extension.

- Right-click → Markdown PDF: Export (pdf).

### <span style="color: #059669;">Local — command line</span>

```bash
# Option A — pandoc (best quality)
pandoc RAG-GUIDE.md -o RAG-GUIDE.pdf --pdf-engine=xelatex

# Option B — md-to-pdf (node)
npx md-to-pdf RAG-GUIDE.md
```

> ⚠️ ASCII diagrams may reflow in some converters. For pixel-perfect output, use the Markdown PDF VS Code extension or pandoc with a monospace code font, or convert diagrams to images separately.

End of guide.
