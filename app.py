import streamlit as st
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from collections import deque
import re
import numpy as np
import json
import time
from typing import List, Dict, Tuple, Any
from openai import OpenAI

# -------------- Embedding Model Loader --------------

@st.cache_resource(show_spinner=True)
def load_instructor_model(model_name: str = "hkunlp/instructor-xl"):
    try:
        from InstructorEmbedding import INSTRUCTOR
    except Exception as e:
        st.error(
            "InstructorEmbedding package not found.\n"
            "Please install it: pip install InstructorEmbedding\n"
            "Additionally, you may need: pip install sentence-transformers"
        )
        st.stop()
    try:
        model = INSTRUCTOR(model_name)
        return model
    except Exception as e:
        st.error(f"Failed to load embedding model '{model_name}': {e}")
        st.stop()


# -------------- Utilities --------------

def is_same_domain(url: str, base_netloc: str) -> bool:
    try:
        netloc = urlparse(url).netloc
        return (netloc == base_netloc) or netloc.endswith("." + base_netloc)
    except Exception:
        return False


def normalize_url(link: str) -> str:
    # Remove URL fragments and excessive slashes
    link = link.split("#")[0]
    link = re.sub(r"/+$", "", link)
    return link


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_main_text(soup: BeautifulSoup) -> Tuple[str, str]:
    # Remove non-content tags
    for tag in ["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]:
        for t in soup.find_all(tag):
            t.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = clean_text(soup.title.string)

    # Heuristic: prioritize main content containers if present
    candidates = []
    main_ids_classes = ["content", "main", "post", "article", "entry", "text", "page"]
    for idc in main_ids_classes:
        for el in soup.find_all(attrs={"id": re.compile(idc, re.I)}):
            candidates.append(el.get_text(separator=" ", strip=True))
        for el in soup.find_all(attrs={"class": re.compile(idc, re.I)}):
            candidates.append(el.get_text(separator=" ", strip=True))

    if candidates:
        content = max(candidates, key=len)
    else:
        content = soup.get_text(separator=" ", strip=True)

    content = clean_text(content)
    return title, content


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    if not text:
        return []
    tokens = text.split()
    chunks = []
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = " ".join(tokens[start:end])
        chunks.append(chunk)
        if end == n:
            break
        start = max(end - overlap, 0)
    return chunks


# -------------- Crawler --------------

def crawl_website(start_url: str, max_pages: int = 50, max_depth: int = 2, timeout: int = 10) -> List[Dict[str, Any]]:
    parsed = urlparse(start_url)
    base_netloc = parsed.netloc
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0; +https://streamlit.io)"})

    visited = set()
    queue = deque()
    queue.append((start_url, 0))
    pages = []

    pbar = st.progress(0, text="Crawling website...")
    processed = 0

    while queue and len(pages) < max_pages:
        url, depth = queue.popleft()
        url = normalize_url(url)
        if url in visited:
            continue
        visited.add(url)
        if depth > max_depth:
            continue
        if not is_same_domain(url, base_netloc):
            continue

        try:
            resp = session.get(url, timeout=timeout, allow_redirects=True)
        except Exception:
            continue

        ctype = resp.headers.get("Content-Type", "")
        if "text/html" not in ctype:
            continue
        if not resp.text:
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        title, content = extract_main_text(soup)
        if content:
            pages.append({"url": url, "title": title, "text": content})

        # Extract links
        for a in soup.find_all("a", href=True):
            href = a.get("href")
            if not href:
                continue
            abs_url = urljoin(url, href)
            abs_url = normalize_url(abs_url)
            if abs_url and abs_url not in visited and is_same_domain(abs_url, base_netloc):
                queue.append((abs_url, depth + 1))

        processed += 1
        pbar.progress(min(processed / float(max_pages), 1.0), text=f"Crawling website... Collected {len(pages)} pages")

    pbar.empty()
    return pages


# -------------- Embedding & Retrieval --------------

def build_corpus_chunks(pages: List[Dict[str, Any]], chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks = []
    doc_id = 0
    for page in pages:
        doc_id += 1
        text = page.get("text", "")
        title = page.get("title", "")
        url = page.get("url", "")
        parts = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for idx, part in enumerate(parts):
            chunks.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": idx,
                    "title": title,
                    "url": url,
                    "content": part,
                }
            )
    return chunks


def embed_chunks(model, chunks: List[Dict[str, Any]], batch_size: int = 4) -> np.ndarray:
    if not chunks:
        return np.zeros((0, 768), dtype=np.float32)

    instruction = "Represent the passage for retrieving supporting evidence in response to a question."
    texts = [c["content"] for c in chunks]

    vectors = []
    total = len(texts)
    embed_bar = st.progress(0.0, text="Embedding chunks...")
    for i in range(0, total, batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_inputs = [[instruction, t] for t in batch_texts]
        try:
            emb = model.encode(batch_inputs)
        except Exception as e:
            st.error(f"Embedding error: {e}")
            raise
        vectors.append(emb)
        embed_bar.progress(min((i + len(batch_texts)) / float(total), 1.0), text=f"Embedding chunks... {i + len(batch_texts)}/{total}")
    embed_bar.empty()
    embeddings = np.vstack(vectors).astype(np.float32)
    return embeddings


def embed_query(model, query: str) -> np.ndarray:
    instruction = "Represent the question for retrieving the most relevant passages to answer the question."
    vec = model.encode([[instruction, query]])
    return np.array(vec, dtype=np.float32).squeeze(0)


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return np.dot(a_norm, b_norm.T)


def retrieve_top_k(query_vec: np.ndarray, embeddings: np.ndarray, k: int = 5) -> List[int]:
    if embeddings.shape[0] == 0:
        return []
    q = query_vec.reshape(1, -1)
    sims = cosine_sim_matrix(q, embeddings).flatten()
    top_idx = np.argsort(-sims)[:k]
    return top_idx.tolist()


# -------------- OpenAI Completion --------------

def generate_answer_with_openai(contexts: List[Dict[str, Any]], question: str, model_name: str = "gpt-4") -> str:
    client = OpenAI()

    context_blocks = []
    citations = []
    for i, ctx in enumerate(contexts, start=1):
        block = f"Source {i} | Title: {ctx.get('title','').strip() or 'Untitled'} | URL: {ctx.get('url','')}\nExcerpt:\n{ctx.get('content','')}"
        context_blocks.append(block)
        citations.append(ctx.get("url", ""))

    context_text = "\n\n---\n\n".join(context_blocks)
    # Ensure clause mentions the reference site explicitly
    instructions = (
        "You are a helpful assistant. Answer the user's question strictly using the provided context from prabhupadabooks.com. "
        "If the answer is not contained in the context, say you do not know. "
        "Cite the sources inline where appropriate and include a final line: Reference: https://prabhupadabooks.com"
    )

    messages = [
        {"role": "system", "content": instructions},
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nContext (from prabhupadabooks.com):\n{context_text}\n\nPlease provide a concise, well-structured answer with citations.",
        },
    ]

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = f"OpenAI API error: {e}"

    return answer


# -------------- Streamlit App --------------

def init_session_state():
    if "pages" not in st.session_state:
        st.session_state.pages = []
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "embeddings" not in st.session_state:
        st.session_state.embeddings = np.zeros((0, 1024), dtype=np.float32)
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def main():
    st.set_page_config(page_title="RAG Chatbot - prabhupadabooks.com", layout="wide")
    init_session_state()

    st.title("RAG Chatbot for prabhupadabooks.com")
    st.caption(
        "This app crawls and indexes content from prabhupadabooks.com (books, lectures, articles, conversations, etc.), "
        "creates embeddings with hkunlp/instructor-xl, and answers questions grounded in the scraped content.\n\n"
        "Note: Responses include the clause: Reference: https://prabhupadabooks.com"
    )

    with st.sidebar:
        st.header("Settings")
        default_url = "https://prabhupadabooks.com"
        base_url = st.text_input("Base URL", value=default_url)
        max_pages = st.number_input("Max pages to crawl", min_value=1, max_value=2000, value=50, step=10)
        max_depth = st.number_input("Max crawl depth", min_value=0, max_value=10, value=2, step=1)
        chunk_size = st.number_input("Chunk size (words)", min_value=200, max_value=4000, value=1200, step=100)
        overlap = st.number_input("Chunk overlap (words)", min_value=0, max_value=1000, value=200, step=50)
        top_k = st.number_input("Top-K passages", min_value=1, max_value=20, value=5, step=1)
        st.markdown("---")
        st.markdown("OpenAI model for generation:")
        gen_model = st.selectbox("Chat model", options=["gpt-4", "gpt-3.5-turbo"], index=0)
        st.markdown("---")
        st.info(
            "Important:\n"
            "- You need an environment variable OPENAI_API_KEY set to use this app.\n"
            "- Embedding model 'hkunlp/instructor-xl' is large and may require significant resources."
        )

    tab_index, tab_chat = st.tabs(["Crawl & Index", "Chat"])

    with tab_index:
        st.subheader("Crawl website and build index")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Crawl Website", use_container_width=True):
                with st.spinner("Crawling in progress..."):
                    start_time = time.time()
                    pages = crawl_website(base_url, int(max_pages), int(max_depth))
                    st.session_state.pages = pages
                    elapsed = time.time() - start_time
                    st.success(f"Crawled {len(pages)} pages in {elapsed:.1f}s")

        with col2:
            if st.button("Build Embeddings", use_container_width=True):
                if not st.session_state.get("pages"):
                    st.warning("No pages available. Please crawl the website first.")
                else:
                    with st.spinner("Loading embedding model..."):
                        model = load_instructor_model("hkunlp/instructor-xl")
                    with st.spinner("Chunking and embedding..."):
                        chunks = build_corpus_chunks(
                            st.session_state.pages,
                            chunk_size=int(chunk_size),
                            overlap=int(overlap),
                        )
                        embeddings = embed_chunks(model, chunks, batch_size=4)
                        st.session_state.chunks = chunks
                        st.session_state.embeddings = embeddings
                        st.success(f"Created {len(chunks)} chunks with embeddings of shape {embeddings.shape}")

        if st.session_state.get("pages"):
            st.markdown("Preview crawled pages:")
            sample = st.session_state.pages[:5]
            for p in sample:
                st.write(f"- {p['title'] or 'Untitled'} | {p['url']}")

        if st.session_state.get("chunks"):
            st.markdown("Sample chunks:")
            for c in st.session_state.chunks[:3]:
                st.write(f"URL: {c['url']}")
                st.write(c["content"][:400] + ("..." if len(c["content"]) > 400 else ""))
                st.markdown("---")

        if st.session_state.get("chunks") and st.session_state.get("embeddings") is not None and st.session_state.embeddings.size > 0:
            chunks_json = json.dumps(st.session_state.chunks, ensure_ascii=False, indent=2)
            st.download_button(
                label="Download chunk metadata (JSON)",
                data=chunks_json,
                file_name="chunks.json",
                mime="application/json",
                use_container_width=True,
            )
            # Save embeddings as npz in memory buffer
            import io
            buf = io.BytesIO()
            np.savez_compressed(buf, embeddings=st.session_state.embeddings)
            st.download_button(
                label="Download embeddings (.npz)",
                data=buf.getvalue(),
                file_name="embeddings.npz",
                mime="application/octet-stream",
                use_container_width=True,
            )

    with tab_chat:
        st.subheader("Chat grounded in prabhupadabooks.com")
        st.caption("Answers are generated by OpenAI GPT and grounded in chunks retrieved from the embedded index. Reference: https://prabhupadabooks.com")

        if not (st.session_state.get("chunks") and st.session_state.get("embeddings") is not None and st.session_state.embeddings.size > 0):
            st.warning("No index available. Please crawl and build embeddings first in the 'Crawl & Index' tab.")
        else:
            # Display chat history
            for role, content in st.session_state.chat_history:
                with st.chat_message(role):
                    st.markdown(content)

            user_input = st.chat_input("Ask about books, lectures, articles, or conversations from prabhupadabooks.com")
            if user_input:
                with st.spinner("Retrieving relevant passages..."):
                    model = load_instructor_model("hkunlp/instructor-xl")
                    q_vec = embed_query(model, user_input)
                    top_idx = retrieve_top_k(q_vec, st.session_state.embeddings, k=int(top_k))
                    contexts = [st.session_state.chunks[i] for i in top_idx]

                with st.spinner("Generating answer with OpenAI..."):
                    answer = generate_answer_with_openai(contexts, user_input, model_name=gen_model)

                st.session_state.chat_history.append(("user", user_input))
                st.session_state.chat_history.append(("assistant", answer))

                with st.chat_message("user"):
                    st.markdown(user_input)
                with st.chat_message("assistant"):
                    st.markdown(answer)

                # Show sources
                st.markdown("Top sources:")
                shown = set()
                for ctx in contexts:
                    if ctx["url"] in shown:
                        continue
                    st.write(f"- {ctx['title'] or 'Untitled'} | {ctx['url']}")
                    shown.add(ctx["url"])

        st.markdown("---")
        st.info(
            "Note on models:\n"
            "- Embeddings use: hkunlp/instructor-xl (Hugging Face).\n"
            "- Response generation uses: OpenAI GPT chat models (gpt-4 or gpt-3.5-turbo)."
        )


if __name__ == "__main__":
    main()