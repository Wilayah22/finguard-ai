import os
import json
from pypdf import PdfReader

DATA_DIR = "data"
OUTPUT_FILE = "chunks.json"
CHUNK_SIZE = 800  # عدد الأحرف التقريبي لكل قطعة

def load_pdf_text(filepath):
    reader = PdfReader(filepath)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text

def chunk_text(text, chunk_size=CHUNK_SIZE):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    chunks = []
    current = ""
    for line in lines:
        if len(current) + len(line) < chunk_size:
            current += " " + line
        else:
            if current:
                chunks.append(current.strip())
            current = line
    if current:
        chunks.append(current.strip())
    return chunks

def main():
    all_chunks = []
    for filename in sorted(os.listdir(DATA_DIR)):
        if not filename.lower().endswith(".pdf"):
            continue
        filepath = os.path.join(DATA_DIR, filename)
        print(f"Reading {filename} ...")
        text = load_pdf_text(filepath)
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "source": filename,
                "chunk_id": i,
                "text": chunk
            })
        print(f"  -> {len(chunks)} chunks")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\nDone! Total chunks: {len(all_chunks)}")
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
