import json
import math
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv(override=True)

RAW_DATA_DIR = Path("data/raw")
INDEX_PATH = Path("data/index_v1.json")
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

openai_client = OpenAI()


class RAGResponse(BaseModel):
    answer: str
    retrieved_chunks: list[str]
    latency_sec: float


def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 150) -> list[str]:
    """Naive fixed-size character chunking (~350-500 tokens)."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start: start + chunk_size])
        start += chunk_size - overlap
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def index_corpus() -> int:
    """Chunks files in data/raw/, embeds them in one batch, and saves to JSON."""
    records = []
    for file_path in RAW_DATA_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_text(text)):
            records.append(
                {
                    "id": f"{file_path.stem}_chunk_{i}",
                    "source": file_path.name,
                    "text": chunk,
                }
            )

    if not records:
        return 0

    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[r["text"] for r in records],
    )

    for record, item in zip(records, response.data):
        record["embedding"] = item.embedding

    INDEX_PATH.write_text(json.dumps(
        records, ensure_ascii=False), encoding="utf-8")
    return len(records)


def query_rag(question: str, n_results: int = 3) -> RAGResponse:
    """Retrieves top-k chunks via cosine similarity and generates an answer."""
    start_time = time.perf_counter()

    records = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    q_embedding = (
        openai_client.embeddings.create(model=EMBEDDING_MODEL, input=question)
        .data[0]
        .embedding
    )

    scored = [
        (cosine_similarity(q_embedding, r["embedding"]), r["text"])
        for r in records
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    chunks = [text for _, text in scored[:n_results]]
    context = "\n\n---\n\n".join(chunks)

    completion = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Þú ert sérfræðingur í íslenskum skattareglum. Svaraðu spurningunni "
                    "eingöngu út frá meðfylgjandi texta. Ef svarið finnst ekki í textanum, "
                    "segðu skýrt að þú hafir ekki upplýsingar til að svara."
                ),
            },
            {
                "role": "user",
                "content": f"Texti:\n{context}\n\nSpurning: {question}",
            },
        ],
    )

    latency = round(time.perf_counter() - start_time, 3)
    answer = completion.choices[0].message.content or ""

    return RAGResponse(
        answer=answer,
        retrieved_chunks=chunks,
        latency_sec=latency,
    )


if __name__ == "__main__":
    count = index_corpus()
    print(f"Indexed {count} chunks into {INDEX_PATH}.\n")

    test_q = "Hver er mánaðarlegur persónuafsláttur á Íslandi árið 2026?"
    res = query_rag(test_q)
    print(f"Answer ({res.latency_sec}s):\n{res.answer}")
