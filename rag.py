"""Minimal retrieval-augmented generation over Arabic documents.

Retrieval is real: TF-IDF vectors + cosine similarity, computed locally.
Generation is a pluggable step: without an API key the tool returns the
retrieved passages and an extractive answer, so it always runs offline.
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOC_DIR = Path(__file__).parent / "data" / "docs"
ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")


def normalize(text: str) -> str:
    """Light Arabic normalisation: strip diacritics, unify alef/ya/ta-marbuta."""
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ة", "ه", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk(text: str, max_words: int = 60) -> list[str]:
    """Split a document into overlapping word windows so long files retrieve well."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max_words // 2
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), step)]


@dataclass
class Passage:
    doc: str
    text: str
    score: float


class Retriever:
    def __init__(self, doc_dir: Path = DOC_DIR):
        self.passages: list[Passage] = []
        texts: list[str] = []
        for path in sorted(doc_dir.glob("*.txt")):
            for piece in chunk(normalize(path.read_text(encoding="utf-8"))):
                self.passages.append(Passage(doc=path.stem, text=piece, score=0.0))
                texts.append(piece)
        if not texts:
            raise SystemExit(f"no .txt documents found in {doc_dir}")
        self.vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, question: str, k: int = 3) -> list[Passage]:
        q = self.vectorizer.transform([normalize(question)])
        scores = cosine_similarity(q, self.matrix).ravel()
        order = np.argsort(scores)[::-1][:k]
        return [Passage(self.passages[i].doc, self.passages[i].text, float(scores[i]))
                for i in order if scores[i] > 0]


def extractive_answer(passages: list[Passage], question: str) -> str:
    """Cheap baseline answer: the sentence from the best passage that overlaps the question most."""
    if not passages:
        return "لم أجد أي مقطع ذا يطابق السؤال."
    terms = set(normalize(question).split())
    best, best_hits = "", 0
    for sentence in re.split(r"(?<=[.!؟])\s+", passages[0].text):
        hits = len(terms & set(normalize(sentence).split()))
        if hits > best_hits:
            best, best_hits = sentence, hits
    return best or passages[0].text


def generate(passages: list[Passage], question: str) -> str:
    """Use an LLM when a key is present; otherwise fall back to the extractive answer."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return extractive_answer(passages, question)
    try:
        from openai import OpenAI
    except ImportError:
        return extractive_answer(passages, question)
    context = "\n\n".join(f"[{p.doc}] {p.text}" for p in passages)
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "أجب من المقاطع المعطاة فقط، وبالعربية. لو المعلومة غير موجودة قل ذلك."},
            {"role": "user", "content": f"المقاطع:\n{context}\n\nالسؤال: {question}"},
        ],
    )
    return response.choices[0].message.content.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question over the local Arabic documents.")
    parser.add_argument("question", help="السؤال بالعربية")
    parser.add_argument("-k", type=int, default=3, help="number of passages to retrieve")
    args = parser.parse_args()

    retriever = Retriever()
    passages = retriever.search(args.question, k=args.k)
    print(f"\nالسؤال: {args.question}\n")
    print("المقاطع المسترجعة:")
    for i, p in enumerate(passages, 1):
        print(f"  {i}. [{p.doc}] ({p.score:.3f}) {p.text[:120]}...")
    print(f"\nالإجابة:\n{generate(passages, args.question)}\n")


if __name__ == "__main__":
    main()
