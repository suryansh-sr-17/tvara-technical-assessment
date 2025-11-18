# mvp_embedding_search.py
# Minimal functional MVP for embedding + similarity search using sentence-transformers
# NOTE: requires sentence-transformers, torch, numpy, scikit-learn (for cosine), PyPDF2 (optional)

import os
import argparse
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Optional PDF extraction
try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

MODEL_NAME = "intfloat/e5-small-v2"

def load_model(model_name=MODEL_NAME, device=None):
    """
    Load the sentence-transformers model.
    device can be 'cpu' or 'cuda' (if available). If None, the library auto-detects.
    """
    model = SentenceTransformer(model_name, device=device)
    return model

def pdf_to_sentences(pdf_path, max_chars_per_chunk=400):
    """
    Very small PDF extractor that returns short chunks (approx sentence-level).
    If PyPDF2 isn't installed or pdf_path is None, returns [].
    """
    if PdfReader is None:
        raise RuntimeError("PyPDF2 not available. Install with `pip install PyPDF2` to extract PDF text.")
    reader = PdfReader(pdf_path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text.append(page_text)
    full = "\n".join(text).strip()
    # simple heuristic to split — split on newline + sentence punctuation
    raw_chunks = []
    for part in full.split("\n"):
        part = part.strip()
        if not part:
            continue
        # naive split by period + question + exclamation
        tokens = []
        sentence = ""
        for ch in part:
            sentence += ch
            if ch in ".?!" and len(sentence.strip()) > 20:
                tokens.append(sentence.strip())
                sentence = ""
        if sentence.strip():
            tokens.append(sentence.strip())
        for t in tokens:
            # chunk longer sentences into sub-chunks
            if len(t) <= max_chars_per_chunk:
                raw_chunks.append(t)
            else:
                # split into approx-equal pieces by whitespace
                words = t.split()
                chunk = []
                charcount = 0
                for w in words:
                    chunk.append(w)
                    charcount += len(w) + 1
                    if charcount > max_chars_per_chunk:
                        raw_chunks.append(" ".join(chunk))
                        chunk = []
                        charcount = 0
                if chunk:
                    raw_chunks.append(" ".join(chunk))
    # dedupe & filter
    chunks = [c for i, c in enumerate(raw_chunks) if c and c not in raw_chunks[:i]]
    return chunks

def embed_sentences(model, sentences, batch_size=32):
    """
    Return np.array of embeddings (n x d)
    """
    embeddings = model.encode(sentences, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings

def similarity_search(query, sentences, sentence_embeddings, model, top_k=3):
    """
    Run a simple cosine similarity search (embeddings assumed normalized).
    Returns list of (sentence, score) sorted by score desc.
    """
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    # cosine similarity between query and each sentence (both normalized => dot product)
    sims = (sentence_embeddings @ q_emb[0]).astype(float)  # dot product since normalized
    idx = np.argsort(-sims)[:top_k]
    results = [(sentences[i], float(sims[i])) for i in idx]
    return results

def main(args):
    # 1) load model
    print(f"Loading model {MODEL_NAME} ... (this downloads model the first time)")
    model = load_model(MODEL_NAME, device=args.device)
    print("Model loaded.")

    # 2) prepare sentences
    if args.pdf and os.path.exists(args.pdf):
        print(f"Extracting text from PDF: {args.pdf}")
        sentences = pdf_to_sentences(args.pdf)
        if not sentences:
            print("No sentences extracted from PDF; falling back to example lines.")
    else:
        sentences = []

    if not sentences:
        # default small set of example sentences (3-5 lines)
        sentences = [
            "The cat sat on the mat and watched the birds outside.",
            "A quick brown fox jumps over the lazy dog during the morning run.",
            "Machine learning models can find patterns in large datasets.",
            "The local bakery sells the best sourdough in town every Sunday.",
            "Python is commonly used for data science and machine learning."
        ]
        print("Using default example sentences.")

    print(f"Number of candidate sentences: {len(sentences)}")

    # 3) compute embeddings
    print("Computing embeddings for candidate sentences...")
    sent_emb = embed_sentences(model, sentences, batch_size=args.batch_size)
    print(f"Embeddings shape: {sent_emb.shape}")

    # 4) run query (use provided or default)
    query = args.query or "How do machine learning models work?"
    print(f"\nQuery: {query}\nSearching top {args.top_k}...")

    results = similarity_search(query, sentences, sent_emb, model, top_k=args.top_k)
    print("\nTop results:")
    for i, (s, score) in enumerate(results, 1):
        print(f"{i}. (score {score:.4f}) {s}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tiny MVP: embed sentences with intfloat/e5-small-v2 and run similarity search")
    parser.add_argument("--pdf", type=str, default=None, help="Optional small PDF path to extract text from")
    parser.add_argument("--query", type=str, default=None, help="Query string")
    parser.add_argument("--top_k", type=int, default=3, help="Return top K results")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for encoding")
    parser.add_argument("--device", type=str, default=None, help="Device for model (e.g. 'cpu' or 'cuda'). Let sentence-transformers auto-detect if unset.")
    args = parser.parse_args()
    main(args)
