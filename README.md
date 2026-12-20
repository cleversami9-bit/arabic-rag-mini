# Arabic RAG Mini

A small, honest retrieval-augmented generation (RAG) system over Arabic text.
Retrieval is real (TF-IDF + cosine similarity); generation is pluggable, so the
project runs with no API key and no external service.

## What it does

1. Loads every `.txt` file in `data/docs/`.
2. Normalises Arabic text: strips diacritics, unifies alef/ya/ta-marbuta.
3. Splits documents into overlapping 60-word windows.
4. Vectorises the windows with TF-IDF (unigrams + bigrams).
5. Retrieves the top-k windows for a question by cosine similarity.
6. Answers: with `OPENAI_API_KEY` set it asks an LLM to answer **only** from the
   retrieved passages; without a key it falls back to an extractive answer so
   the pipeline still works offline.

## Run it

```bash
pip install -r requirements.txt
python rag.py "ايه هو RAG"
python evaluate.py
```

## Why Arabic normalisation matters

Arabic spelling varies: `إ/أ/آ/ا`, `ى/ي`, `ة/ه`, and diacritics that appear in
some texts and not others. Without normalisation, `مستشفى` and `مستشفي` are two
different tokens and retrieval silently misses. Normalising both the documents
and the query is what makes the match work.

## The eval result, and the one that fails

`evaluate.py` scores 4/5 today. The miss is `ازاي اسعر حقيبة خرز` (how do I price a
beaded bag): the document says `تُسعَّر` and `حقائب`, and the question says `اسعر`
and `حقيبة`, so the two share no token. That miss is the point of keeping the
eval: it shows exactly where lexical retrieval breaks and why embeddings are the
next step.

## Limits (read this before claiming it does more)

- TF-IDF is lexical: it matches words, not meaning. A paraphrase with different
  vocabulary will miss. Replacing the vectoriser with sentence embeddings is the
  obvious next step.
- The extractive fallback picks a sentence, it does not reason.
- No index persistence, no reranking, no chunk-level metadata beyond the file name.

## Next steps worth doing

1. Swap TF-IDF for `sentence-transformers` embeddings and compare the eval hit rate.
2. Add a reranker over the top 20 candidates.
3. Persist the index (FAISS or SQLite + vectors) so startup is instant.
