import os
from config import *
import io
import pytesseract
import pandas as pd
import uuid
from PIL import Image
import fitz  # PyMuPDF for images inside PDFs
from qdrant_client.http import models as qm
from qdrant_client.models import PointStruct


def extract_pdf_text(file_path):
    """Extract text and OCR images inside PDF."""
    text = ""
    doc = fitz.open(file_path)

    for i, page in enumerate(doc):
        text += f"[PAGE {i+1}]\n"
        # Normal text
        text += page.get_text("text") + "\n"

        # Extract and OCR images
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_data = base_image["image"]
            image = Image.open(io.BytesIO(image_data))

            ocr_text = pytesseract.image_to_string(image)
            if ocr_text.strip():
                text += f"[PAGE {i+1} - IMAGE {img_index+1} OCR]\n{ocr_text}\n"

    doc.close()
    return redact_text(text)

def extract_excel_text(file_path):
    df = pd.read_excel(file_path, sheet_name=None)
    text = ""
    for sheet, data in df.items():
        text += f"[SHEET {sheet}]\n"
        text += data.to_string(index=False) + "\n"
    return redact_text(text)

def chunk_text(text, chunk_size=500):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i+chunk_size])

# -------------------------
# EMBEDDING + QDRANT
# -------------------------
def get_embedding(text):
    response = client.embeddings.create(
        model=MODEL,
        input=text
    )
    return response.data[0].embedding

def store_document(chunks, file_name):
    points = []
    for chunk in chunks:
        embedding = get_embedding(chunk)
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={"text": chunk, "source": file_name}
            )
        )
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

def search(query, top_k=5):
    query_embedding = get_embedding(redact_text(query))
    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )
    results = response.points
    return [(hit.payload["source"], hit.payload["text"], hit.score) for hit in results]


def ask(question, top_k=5):
    # 1. Retrieve relevant chunks
    query_embedding = get_embedding(redact_text(question))
    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )
    results = response.points

    context = "\n\n".join([hit.payload["text"] for hit in results])

    # 2. Ask LLM with context
    prompt = f"""
    You are a helpful assistant. Use the context below to answer the question.

    Context:
    {context}

    Question: {question}

    Answer:
    """

    completion = client.chat.completions.create(
        model="gpt-5",  # or gpt-4.1 if you have access
        messages=[{"role": "user", "content": prompt}]
    )

    return completion.choices[0].message.content
# -------------------------
# MAIN
# -------------------------
VECTOR_SIZE = 3072

if __name__ == "__main__":

    if COLLECTION_NAME not in [c.name for c in qdrant.get_collections().collections]:
        print("Collection creation started")
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=qm.VectorParams(size=VECTOR_SIZE, distance=qm.Distance.COSINE),
        )

    files = [
        os.path.join(FOLDER_PATH, f)
        for f in os.listdir(FOLDER_PATH)
        if f.endswith((".pdf", ".xlsx")) and not f.startswith("~$")
    ]

    for file_path in files:
        print(f"Processing {file_path} ...")
        if file_path.endswith(".pdf"):
            text = extract_pdf_text(file_path)
        else:
            text = extract_excel_text(file_path)

        chunks = list(chunk_text(text))
        store_document(chunks, os.path.basename(file_path))

    print("\n Search Results:")
    results = search("give me a tps test cases")
    for src, txt, score in results:
        print(f"\nSource: {src}\nScore: {score:.4f}\nText: {txt[:300]}...")
