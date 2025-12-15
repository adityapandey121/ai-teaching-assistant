import os
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


# ============ CONFIG ============
TRANSCRIPTS_DIR = "transcripts"   # folder containing lec1.txt, lec2.txt, ...
CHUNK_SIZE = 500                  # characters per chunk
TOP_K = 3                         # how many chunks to use in answer
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LM_MODEL_NAME = "microsoft/phi-1_5"   # smaller than phi-2, friendlier to RAM
# ================================


# ---------- DATA LOADING ----------

@st.cache_data(show_spinner="Loading and chunking transcripts...")
def load_chunks(transcripts_dir: str, chunk_size: int):
    """
    Read all .txt transcripts and cut them into simple fixed-size chunks.
    Returns:
        chunks: list[dict] with keys: source, chunk_id, text
        corpus_texts: list[str] texts only
    """
    chunks = []

    if not os.path.exists(transcripts_dir):
        raise RuntimeError(
            f"Folder '{transcripts_dir}' not found. "
            "Create it and put your lec1.txt, lec2.txt, ... inside."
        )

    files = [f for f in os.listdir(transcripts_dir) if f.endswith(".txt")]
    files = sorted(files)

    if not files:
        raise RuntimeError(
            f"No .txt files found in '{transcripts_dir}'. "
            "Please upload your lecture transcripts there."
        )

    for file_name in files:
        full_path = os.path.join(transcripts_dir, file_name)
        with open(full_path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        # cut the long text into smaller character chunks
        for i in range(0, len(text), chunk_size):
            chunk_text = text[i : i + chunk_size].strip()
            if len(chunk_text) < 40:
                continue  # skip tiny junk
            chunks.append(
                {
                    "source": file_name,
                    "chunk_id": i // chunk_size,
                    "text": chunk_text,
                }
            )

    corpus_texts = [c["text"] for c in chunks]
    return chunks, corpus_texts


# ---------- MODELS ----------

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model():
    return SentenceTransformer(EMBED_MODEL_NAME)


@st.cache_resource(show_spinner="Loading language model (may take a bit)...")
def get_lm():
    tokenizer = AutoTokenizer.from_pretrained(LM_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(LM_MODEL_NAME)
    return tokenizer, model


@st.cache_data(show_spinner="Computing embeddings for all chunks...")
def compute_corpus_embeddings(corpus_texts):
    embed_model = get_embedding_model()
    # numpy array (num_chunks, dim)
    embeddings = embed_model.encode(corpus_texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


# ---------- RAG HELPERS ----------

def retrieve_relevant_chunks(question: str, chunks, corpus_embeddings, top_k: int = TOP_K):
    """
    Simple cosine similarity between question embedding and all chunk embeddings.
    Returns best chunk dicts + their scores.
    """
    embed_model = get_embedding_model()
    q_emb = embed_model.encode([question], convert_to_numpy=True)[0]

    # cosine similarity
    num = np.dot(corpus_embeddings, q_emb)
    den = np.linalg.norm(corpus_embeddings, axis=1) * np.linalg.norm(q_emb)
    scores = num / (den + 1e-10)

    best_idx = np.argsort(scores)[::-1][:top_k]
    best_chunks = [chunks[i] for i in best_idx]
    best_scores = [scores[i] for i in best_idx]

    return best_chunks, best_scores


def build_prompt(question: str, chunks):
    """
    Build a simple prompt for the LLM using retrieved chunks.
    """
    context = "\n\n".join(
        [f"[From {c['source']} chunk {c['chunk_id']}]\n{c['text']}" for c in chunks]
    )

    prompt = (
        "You are a helpful teaching assistant. "
        "Answer the question using ONLY the lecture notes in the context. "
        "If the answer is not in the context, say you are not sure.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
    return prompt


def generate_answer(question: str, chunks):
    """
    Use the small LLM to generate final answer from retrieved chunks.
    """
    tokenizer, lm_model = get_lm()
    prompt = build_prompt(question, chunks)

    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = lm_model.generate(
            **inputs,
            max_new_tokens=220,
            temperature=0.4,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    # Split on "Answer:" to remove prompt echo
    if "Answer:" in full_text:
        answer = full_text.split("Answer:")[-1].strip()
    else:
        answer = full_text.strip()
    return answer


# ---------- STREAMLIT UI ----------

def main():
    st.set_page_config(page_title="AI Teaching Assistant", page_icon="🎓", layout="wide")

    st.title("🎓 AI Teaching Assistant")
    st.write("Ask questions from your lecture videos (powered by RAG).")

    # Load data + embeddings once
    try:
        chunks, corpus_texts = load_chunks(TRANSCRIPTS_DIR, CHUNK_SIZE)
        corpus_embeddings = compute_corpus_embeddings(corpus_texts)
    except Exception as e:
        st.error(str(e))
        st.stop()

    question = st.text_input("Enter your question:")

    if st.button("Get Answer"):
        if not question.strip():
            st.warning("Please type a question first.")
            st.stop()

        with st.spinner("Thinking using your lectures..."):
            best_chunks, scores = retrieve_relevant_chunks(
                question, chunks, corpus_embeddings, TOP_K
            )
            answer = generate_answer(question, best_chunks)

        st.subheader("Answer")
        st.write(answer)

        # Optional: show retrieved chunks
        with st.expander("Show context used"):
            for c, s in zip(best_chunks, scores):
                st.markdown(
                    f"{c['source']} — chunk {c['chunk_id']} (score={s:.3f})\n\n{c['text']}\n"
                )


if _name_ == "_main_":
    main()