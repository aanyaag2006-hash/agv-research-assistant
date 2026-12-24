
import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from groq import Groq

folder = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(folder, "agv_knowledge_base.pkl"), "rb") as f:
    chunks = pickle.load(f)

embeddings = np.load(os.path.join(folder, "agv_embeddings.npy"))

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

tokenized_chunks = [chunk["text"].lower().split() for chunk in chunks]
bm25 = BM25Okapi(tokenized_chunks)

client = Groq(api_key=os.environ["GROQ_API_KEY"])


def search_documents(query, top_k=5):
    query_embedding = embedding_model.encode(
        [query], normalize_embeddings=True
    )[0]
    similarities = embeddings @ query_embedding
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        {
            "score": float(similarities[i]),
            "title": chunks[i]["title"],
            "url": chunks[i]["url"],
            "chunk_id": int(i),
            "text": chunks[i]["text"]
        }
        for i in top_indices
    ]


def bm25_search(query, top_k=5):
    scores = bm25.get_scores(query.lower().split())
    top_indices = scores.argsort()[::-1][:top_k]

    return [
        {
            "score": float(scores[i]),
            "title": chunks[i]["title"],
            "url": chunks[i]["url"],
            "chunk_id": int(i),
            "text": chunks[i]["text"]
        }
        for i in top_indices
    ]


def hybrid_search(query, top_k=5, search_k=10, rrf_k=60):
    semantic_results = search_documents(query, top_k=search_k)
    keyword_results = bm25_search(query, top_k=search_k)
    fused_scores = {}

    for rank, result in enumerate(semantic_results, start=1):
        cid = result["chunk_id"]
        fused_scores[cid] = fused_scores.get(cid, 0) + 1 / (rrf_k + rank)

    for rank, result in enumerate(keyword_results, start=1):
        cid = result["chunk_id"]
        fused_scores[cid] = fused_scores.get(cid, 0) + 1 / (rrf_k + rank)

    ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    results = []
    seen_titles = set()

    for cid in ranked_ids:
        chunk = chunks[cid]
        if chunk["title"] in seen_titles:
            continue
        seen_titles.add(chunk["title"])

        results.append({
            "chunk_id": cid,
            "score": fused_scores[cid],
            "title": chunk["title"],
            "url": chunk["url"],
            "text": chunk["text"]
        })

        if len(results) == top_k:
            break

    return results


def rerank_results(query, top_k=5, retrieval_k=10):
    results = hybrid_search(query, top_k=retrieval_k)
    pairs = [[query, result["text"]] for result in results]
    scores = reranker.predict(pairs)

    for i, result in enumerate(results):
        result["rerank_score"] = float(scores[i])

    return sorted(
        results, key=lambda x: x["rerank_score"], reverse=True
    )[:top_k]


def generate_answer(query, top_k=5):
    results = rerank_results(query, top_k=top_k)
    context = ""

    for i, result in enumerate(results):
        result["source_id"] = f"S{i+1}"
        context += f"""
[{result['source_id']}]
Title: {result['title']}
URL: {result['url']}
Content:
{result['text']}
"""

    prompt = f"""
Answer the AGV engineering question using ONLY the supplied passages.

Rules:
- Cite every factual technical claim using [S1], [S2], etc.
- Use only source IDs supplied in the context.
- Do not invent facts or sources.
- State when evidence is insufficient.
- Do not infer technical mechanisms without evidence.
- Distinguish patent claims from verified facts.

SOURCE MATERIAL:
{context}

QUESTION:
{query}
"""

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You are a careful AGV engineering research assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return {"answer": completion.choices[0].message.content, "sources": results}


def validate_answer(answer, sources):
    context = "\n".join(
        f"[{s['source_id']}] {s['title']}\n{s['text']}"
        for s in sources
    )

    prompt = f"""
Check the answer using ONLY the source material.

Classify claims as SUPPORTED, INFERRED, or UNSUPPORTED.
Explain unsupported claims.

SOURCE MATERIAL:
{context}

ANSWER:
{answer}
"""

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You are a strict technical fact checker."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1
    )

    return completion.choices[0].message.content


def refine_answer(answer, audit, sources):
    context = "\n".join(
        f"[{s['source_id']}] {s['title']}\n{s['text']}"
        for s in sources
    )

    prompt = f"""
Refine this AGV engineering answer.

- Keep supported claims.
- Remove unsupported claims.
- Clearly label reasonable inferences.
- Preserve citations.
- Do not introduce new facts.
- Mention evidence gaps.

SOURCE MATERIAL:
{context}

FACT-CHECK:
{audit}

ORIGINAL ANSWER:
{answer}

Write the refined answer.
"""

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You are a careful engineering research assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1
    )

    return completion.choices[0].message.content


def ask_agv(query):
    result = generate_answer(query)
    answer = result["answer"]
    sources = result["sources"]

    audit = validate_answer(answer, sources)
    final_answer = refine_answer(answer, audit, sources)

    return {
        "question": query,
        "original_answer": answer,
        "audit": audit,
        "final_answer": final_answer,
        "sources": sources
    }
