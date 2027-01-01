# Logistics document search

[![CI](https://github.com/Parthyyyy/logistics-rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Parthyyyy/logistics-rag-system/actions/workflows/ci.yml)

Ask questions about logistics PDFs in plain language. Every answer comes from the documents and shows the page it came from. If the documents don't answer the question, it says so.

This is called retrieval-augmented generation, or RAG: find the right passages first, then let a language model answer from them.

```mermaid
flowchart LR
  P[PDFs] --> S[Split into passages] --> E[Embeddings, on your computer] --> V[(ChromaDB)]
  Q[Question] --> V -->|close enough| M[Language model on Groq] --> A[Answer with pages]
  V -->|nothing related| N[The documents don't answer this]
```

## Run it

You need Python 3.12 and a free [Groq API key](https://console.groq.com/keys).

```
pip install -r requirements.txt
cp .env.example .env        # then add your key
streamlit run app.py
```

Press **Use the sample handbook** and ask "How long can goods stay in storage?". The first start downloads a 90 MB search model.

With Docker:

```
docker build -t document-search .
docker run -p 8501:8501 -e GROQ_API_KEY=your-key -v documents:/app/data document-search
```

## How it avoids made-up answers

- **A cut-off.** Passages that are too far from the question are dropped. With the sample handbook, related questions measured up to 0.7 and unrelated ones 0.88 and above, so the limit is 0.8. If nothing is left, the language model isn't asked at all.
- **Strict instructions.** The model may use only the numbered passages and must name the ones it used.
- **Visible sources.** You can open the passages under each answer and check them.

None of this makes mistakes impossible, so check the source before you rely on an answer.

## Where things are

| File | Job |
|---|---|
| `library.py` | Reads PDFs, stores passages and searches them |
| `assistant.py` | Builds the question for the language model |
| `app.py` | The page |
| `sample/` | An invented handbook to try it with |

## Check a change

```
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests use small stand-ins for both models, so they need no key or download.

## Limits

Scanned PDFs have no text to read and are refused. Passages are sent to Groq to write the answer. There is no sign-in, and all visitors share one library.

## Background

A group project by six students for the Generative AI part of the Datagami skill course at Medi-Caps University, 2026.
