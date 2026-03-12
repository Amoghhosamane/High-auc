import streamlit as st
import httpx
import time
import os

# Configuration
API_URL = "http://localhost:8000"
st.set_page_config(page_title="High-Precision QA", page_icon="SCAN", layout="wide")

# Custom CSS for a cleaner look
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stTextInput > div > div > input { color: #fff; }
    .metric-card {
        background-color: #161b22;
        padding: 10px;
        border-radius: 10px;
        border: 1px solid #30363d;
        margin-bottom: 10px;
    }
    .citation-tag {
        color: #58a6ff;
        font-family: monospace;
        font-size: 0.85rem;
    }
    </style>
""", unsafe_allow_html=True)

def check_engine_health():
    try:
        resp = httpx.get(f"{API_URL}/health", timeout=2.0)
        return resp.status_code == 200
    except:
        return False

# Sidebar for controls
with st.sidebar:
    st.title("Engine Controls")
    
    if check_engine_health():
        st.success("Engine Online")
    else:
        st.error("Engine Offline (Run 'py app.py')")
    
    st.divider()
    
    folder_path = st.text_input("Ingest Folder Path", placeholder="e.g. temp_uploads")
    if st.button("Start Ingestion"):
        if folder_path:
            with st.spinner(f"Ingesting {folder_path}..."):
                try:
                    # High timeout for large PDF folders
                    resp = httpx.post(f"{API_URL}/ingest-folder?folder_path={folder_path}", timeout=300.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"Ingested {data['chunks_processed']} chunks!")
                        st.rerun()
                    else:
                        st.error(f"Error: {resp.text}")
                except Exception as e:
                    st.error(f"Failed: {str(e)}")
        else:
            st.warning("Please enter a path.")
            
    if st.button("Clear Engine Memory"):
        try:
            httpx.post(f"{API_URL}/clear")
            st.info("Vector store reset.")
            st.rerun()
        except:
            st.error("Failed to clear.")

# Main UI
st.title("High-Precision Reasoning Engine")
st.caption("Grounded Answers • Real-time Metrics • Trusted Citations")

# Chat session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "metrics" in message:
            m = message["metrics"]
            cols = st.columns(3)
            with cols[0]:
                st.markdown(f"**Confidence:** `{m['confidence']:.1f}%`")
            with cols[1]:
                st.markdown(f"**Latency:** `{m['latency']:.0f}ms`")
            with cols[2]:
                st.markdown(f"**Sources:** `{m['citations']}`")

# Chat input
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Reasoning..."):
            try:
                start_time = time.perf_counter()
                resp = httpx.post(f"{API_URL}/ask", json={"question": prompt}, timeout=45.0)
                
                if resp.status_code == 200:
                    data = resp.json()
                    latency = (time.perf_counter() - start_time) * 1000
                    
                    st.markdown(data["answer"])
                    
                    metrics = {
                        "confidence": data.get("confidence", 0) * 100,
                        "latency": latency,
                        "citations": data.get("citations", "N/A")
                    }
                    
                    # Display metrics chips
                    cols = st.columns(3)
                    with cols[0]:
                        st.markdown(f"**Confidence:** `{metrics['confidence']:.1f}%`")
                    with cols[1]:
                        st.markdown(f"**Latency:** `{metrics['latency']:.0f}ms`")
                    with cols[2]:
                        st.markdown(f"**Sources:** `{metrics['citations']}`")
                        
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": data["answer"],
                        "metrics": metrics
                    })
                else:
                    st.error(f"Engine Error: {resp.text}")
            except Exception as e:
                st.error(f"Connection failed. Is the engine running? ({str(e)})")
