
import streamlit as st
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
import requests

# Initialize
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
client = chromadb.Client()

API_KEY = "sk_glt1nue5_K2RsdYjuSdQCTxnUlNxOcTGJ"

def extract_text(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def chunk_text(text, chunk_size=150, overlap=30):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

def ask_sarvam(context_chunks, question):
    context = "\n\n".join(context_chunks)
    prompt = f"""Context:
{context}

Question: {question}
Answer in one sentence only:"""

    response = requests.post(
        "https://api.sarvam.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "sarvam-30b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1500
        }
    )
    message = response.json()['choices'][0]['message']
    content = message['content']
    reasoning = message['reasoning_content']
    if content:
        return content.strip()
    else:
        import re
        clean = re.sub(r'\*+|#{1,6}|\-\s', '', reasoning)
        lines = [l.strip() for l in clean.split('\n') if len(l.strip()) > 20]
        return lines[-1] if lines else reasoning[:200]

# UI
st.title("🏥 Medical Q&A Assistant")
st.subheader("Ask questions about medical documents in Hindi or English")

uploaded_file = st.file_uploader("Upload Medical PDF", type="pdf")

if uploaded_file:
    with st.spinner("Processing PDF..."):
        # Extract and chunk
        text = extract_text(uploaded_file)
        chunks = chunk_text(text)
        
        # Embed and store
        try:
            client.delete_collection("medical_docs")
        except:
            pass
        collection = client.create_collection("medical_docs")
        embeddings = model.encode(chunks).tolist()
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[str(i) for i in range(len(chunks))]
        )
        st.success(f"✅ PDF processed! {len(chunks)} chunks created.")

    question = st.text_input("Ask a question (Hindi or English):", 
                              placeholder="मरीज को कौन सी दवाइयाँ दी गईं?")
    
    if question:
        with st.spinner("Finding answer..."):
            query_embedding = model.encode([question]).tolist()
            results = collection.query(
                query_embeddings=query_embedding,
                n_results=3
            )
            retrieved_chunks = results['documents'][0]
            answer = ask_sarvam(retrieved_chunks, question)
        
        st.markdown("### Answer:")
        st.write(answer)
        
        with st.expander("See retrieved chunks"):
            for i, chunk in enumerate(retrieved_chunks):
                st.write(f"**Chunk {i+1}:**")
                st.write(chunk)
                st.write("---")
