import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

# 1. Extract text from PDF
def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

# 2. Split text into paragraphs
def split_paragraphs(text):
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    return paragraphs

# 3. Build embeddings and FAISS index
def build_index(paragraphs, model_name='all-MiniLM-L6-v2'):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(paragraphs)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return model, index, embeddings

# 4. Main chatbot loop
def run_bot(pdf_path, top_k=3):
    print("Extracting text from PDF...")
    text = extract_text(pdf_path)
    if not text.strip():
        print("No extractable text found in the PDF. Exiting.")
        return

    print("Splitting text into paragraphs...")
    paragraphs = split_paragraphs(text)
    print(f"Total paragraphs: {len(paragraphs)}")

    print("Building embeddings and index...")
    embed_model, index, embeddings = build_index(paragraphs)

    print("\nPDF Information Retriever is ready! Type your questions (type 'exit' to quit).")
    while True:
        query = input("\nYou: ")
        if query.strip().lower() == "exit":
            print("Goodbye!")
            break

        # Embed the query and retrieve top k relevant paragraphs
        query_embedding = embed_model.encode([query])
        D, I = index.search(query_embedding, k=top_k)
        print("\n--- Search Results ---")
        for rank, idx in enumerate(I[0], 1):
            print(f"\nResult {rank}:\n{paragraphs[idx]}")
        print("\n----------------------")

# --- Entry Point ---
if __name__ == "__main__":
    pdf_path = input("Enter your PDF file path: ").strip()
    if not os.path.exists(pdf_path):
        print("File not found.")
    else:
        run_bot(pdf_path, top_k=3)   # Change top_k for more or fewer results
