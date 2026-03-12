import httpx
import sys
import os
import json
import time
import asyncio

API_URL = "http://localhost:8000"

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    print("\n" + "="*60)
    print("   HIGH-PRECISION QA ENGINE (TERMINAL MODE)")
    print("="*60)
    print("Commands: /upload <folder>, /status, /clear, /exit")
    print("-" * 60)

async def ask_question(question):
    print(f"\nProcessing: {question}...")
    start_time = time.perf_counter()
    try:
        # 45s timeout for reasoning
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(f"{API_URL}/ask", json={"question": question})
            if resp.status_code == 200:
                data = resp.json()
                latency = time.perf_counter() - start_time
                
                latency_data = data.get('latency_ms', {})
                print("\n" + "-"*60)
                print(f"AI ANSWER:\n{data['answer']}")
                print("-" * 60)
                print(f"CONFIDENCE: {data.get('confidence', 0)*100:.1f}%")
                print(f"TIMING BREAKDOWN:")
                print(f"   * Retrieval:  {latency_data.get('retrieval', 0)/1000:.2f}s")
                print(f"   * Inference:  {latency_data.get('inference', 0)/1000:.2f}s")
                print(f"   * Validation: {latency_data.get('confidence', 0)/1000:.2f}s")
                print(f"   * TOTAL:      {latency_data.get('total', 0)/1000:.2f}s per question")
                print(f"CITATIONS:  {data.get('citations', 'N/A')}")
                print("-" * 60)
            else:
                print(f"Error: {resp.text}")
    except Exception as e:
        print(f"Connection failed: Ensure 'py app.py' is running and fully loaded.")

async def ingest_folder(path):
    print(f"\nIngesting folder: {path}...")
    print("Warning: Processing large PDFs can take 1-3 minutes. Please wait...")
    try:
        # INCREASED TIMEOUT to 300s for large folders
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(f"{API_URL}/ingest-folder?folder_path={path}")
            if resp.status_code == 200:
                data = resp.json()
                print(f"Success! Ingested {data.get('chunks_processed', 0)} chunks.")
            else:
                print(f"Error: {resp.text}")
    except httpx.ReadTimeout:
        print(f"Ingestion Timed Out: The folder is too large for a single request, but the server might still be processing in the background. Check /status in 1 minute.")
    except Exception as e:
        print(f"Ingestion failed: {str(e)}")

async def get_status():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{API_URL}/health")
            if resp.status_code == 200:
                data = resp.json()
                print("\n" + "-"*30)
                print(f"ENGINE STATUS:")
                print(f"   Chunks Loaded: {data.get('corpus_chunks', 0)}")
                print(f"   Status:        {data.get('status', 'Unknown')}")
                print("-" * 30)
            else:
                print(f"Error: Could not reach engine.")
    except Exception as e:
        print(f"Error: Engine is offline.")

async def main():
    clear_screen()
    print_header()
    
    while True:
        try:
            # Use asyncio.to_thread to prevent EOFError issues in some environments
            user_input = await asyncio.to_thread(input, "\nQuestion > ")
            user_input = user_input.strip()
            
            if not user_input:
                continue
            if user_input.lower() == '/exit':
                break
            if user_input.lower() == '/clear':
                clear_screen()
                print_header()
                continue
            if user_input.lower() == '/status':
                await get_status()
                continue
            if user_input.startswith('/upload '):
                path = user_input.replace('/upload ', '')
                await ingest_folder(path)
                continue
                
            await ask_question(user_input)
            
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

if __name__ == "__main__":
    asyncio.run(main())
