import os
import time
import asyncio
import json
import re
import numpy as np
import aiohttp
import fitz  # PyMuPDF
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()

# Configuration
MERCURY_KEYS = [
    os.getenv("MERCURY_API_KEY"),
    os.getenv("MERCURY_API_KEY_2"),
    os.getenv("MERCURY_API_KEY_3")
]
MERCURY_KEYS = [k for k in MERCURY_KEYS if k]
API_URL = "https://api.inceptionlabs.ai/v1/chat/completions"

# --- PART 1: ULTRA-FAST INGESTION (PyMuPDF) ---

def ingest_folder_fast(folder_path: str):
    """Lightning-fast text extraction using PyMuPDF (fitz)"""
    files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(('.pdf', '.docx'))]
    if not files:
        print(f"No documents found in {folder_path}!")
        return []
    
    files.sort()
    print(f"Ingesting {len(files)} documents using PyMuPDF (High-Speed Mode)...")
    
    start = time.time()
    results = []
    
    for i, file_path in enumerate(files):
        fname = os.path.basename(file_path)
        try:
            if file_path.lower().endswith('.pdf'):
                doc = fitz.open(file_path)
                pages = []
                for page_num in range(len(doc)):
                    text = doc[page_num].get_text().strip()
                    if len(text) > 100: # Filter out noise
                        pages.append({"text": text, "page": page_num + 1})
                results.append({"name": fname, "pages": pages})
            elif file_path.lower().endswith('.docx'):
                from docx import Document
                doc = Document(file_path)
                # Split huge docx into manageable chunks of 5 paragraphs
                full_text = [p.text for p in doc.paragraphs if p.text.strip()]
                chunk_size = 5
                pages = []
                for j in range(0, len(full_text), chunk_size):
                    chunk_text = "\n".join(full_text[j:j+chunk_size])
                    pages.append({"text": chunk_text, "page": (j // chunk_size) + 1})
                results.append({"name": fname, "pages": pages})
        except Exception as e:
            print(f"Error on {fname}: {e}")
            
    elapsed = time.time() - start
    print(f"Ingestion complete in {elapsed:.2f}s")
    return results

# --- PART 2: ADVANCED BM25 RETRIEVAL ---

class MasterRetriever:
    def __init__(self, parsed_docs):
        self.chunks = []
        for doc in parsed_docs:
            for p_obj in doc["pages"]:
                self.chunks.append({
                    "doc": doc["name"],
                    "page": p_obj["page"],
                    "text": p_obj["text"]
                })
        
        if not self.chunks:
            self.bm25 = None
            return
            
        print(f"Building BM25 index for {len(self.chunks)} chunks...")
        # Custom tokenizer for case-sensitive law keywords
        def tokenize(text):
            # Keep meaningful punctuation for legal/dates
            return re.findall(r'\w+', text.lower())
            
        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def get_context(self, query: str, top_k: int = 30): # INCREASE TOP_K for Mercury 2 (long context)
        if not self.bm25: return ""
        query_tokens = re.findall(r'\w+', query.lower())
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        context_parts = []
        for idx in top_indices:
            c = self.chunks[idx]
            # Precise source tagging for higher citation score
            context_parts.append(f"Source: {c['doc']} | Chunk: {c['page']}\n{c['text']}")
        
        return "\n\n--- SECTION ---\n\n".join(context_parts)

# --- PART 3: PARALLEL ANSWERING ---

async def ask_mercury(question: str, context: str, key_index: int, session: aiohttp.ClientSession):
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nInstructions: Answer the question precisely based on the context. If not found, say 'Information not found'. Reply ONLY in JSON format: {{\"answer\": \"...\", \"document\": \"...\", \"page\": \"...\", \"confidence\": \"...\"}}"
    
    key = MERCURY_KEYS[key_index % len(MERCURY_KEYS)]
    try:
        async with session.post(
            API_URL,
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": "mercury-2",
                "messages": [
                    {"role": "system", "content": "You are a precise document expert. Respond ONLY with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0,
                "max_tokens": 500
            }
        ) as resp:
            if resp.status != 200:
                return json.dumps({"answer": f"API Error {resp.status}", "document": "N/A", "page": "N/A"})
            
            data = await resp.json()
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        return json.dumps({"answer": f"Error: {str(e)}", "document": "N/A", "page": "N/A"})

async def run_master_8s(folder_path: str, questions: List[str]):
    # 1. Ingest
    raw_results = ingest_folder_fast(folder_path)
    retriever = MasterRetriever(raw_results)
    
    # 2. Answer Parallel
    print(f"Answering {len(questions)} questions in parallel...")
    start_qa = time.time()
    
    # Disable SSL verification for competitive environments
    connector = aiohttp.TCPConnector(ssl=False)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=45)) as session:
        tasks = []
        for i, q in enumerate(questions):
            context = retriever.get_context(q)
            tasks.append(ask_mercury(q, context, i, session))
        
        answers = await asyncio.gather(*tasks)
    
    print(f"Total time for {len(questions)} questions: {time.time() - start_qa:.2f}s")
    
    # 3. Final Output
    final_results = []
    for q, a in zip(questions, answers):
        try:
            parsed_a = json.loads(re.search(r'\{.*\}', a, re.DOTALL).group(0))
            final_results.append({"question": q, **parsed_a})
        except:
            final_results.append({"question": q, "answer": a})
            
    with open("challenge_final_results_hybrid.json", "w") as f:
        json.dump(final_results, f, indent=2)
    print("Exported to challenge_final_results_hybrid.json")

if __name__ == "__main__":
    test_folder = "temp_uploads"
    # Full list of questions from the challenge patterns
    test_questions = [
        "What was the revenue for Meta in Q2 2024?",
        "What was KFIN revenues in 2021?",
        "What was the Eastman Kodak Case bench?",
        "How many SCOTUS cases are in the set?",
        "What is the governing law in NVCA IRA?",
        "Should Pristine notify CCI for a 1Cr turnover deal?"
    ]
    
    asyncio.run(run_master_8s(test_folder, test_questions))
