import os
import re
import pdfplumber
import docx
import pytesseract
from pdf2image import convert_from_path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configuration
DOCUMENT_FOLDER = "Schemes"
CHUNKS_FOLDER = "PDF_Chunks"

os.makedirs(CHUNKS_FOLDER, exist_ok=True)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=75,
    separators=["\n\n", "\n", " ", ""]
)

def extract_pdf(file_path):
    """Dual-Pass Extractor: Uses digital text first, falls back to AI Vision for scanned images."""
    full_text = []
    filename = os.path.basename(file_path)
    
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            # Pass 1: Try digital text extraction
            text = page.extract_text(layout=False)
            
            # Pass 2: Vision Fallback (If page is blank or has less than 10 characters)
            if not text or len(text.strip()) < 10:
                print(f"   👁️ Vision fallback triggered for {filename} (Page {i+1})")
                try:
                    # Convert just this specific page to an image
                    images = convert_from_path(file_path, first_page=i+1, last_page=i+1)
                    if images:
                        # Use OCR to read the image pixels
                        text = pytesseract.image_to_string(images[0])
                except Exception as e:
                    print(f"   ❌ Vision Error on {filename} (Page {i+1}): {e}")
            
            if text:
                text = re.sub(r'[ \t]+', ' ', text)
                full_text.append(text)
                
    return "\n\n".join(full_text)

def extract_docx(file_path):
    """Extracts text from DOCX, maintaining paragraph structure."""
    doc = docx.Document(file_path)
    full_text = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
    return "\n\n".join(full_text)

def run_chunking_and_saving():
    if not os.path.exists(DOCUMENT_FOLDER):
        print(f"❌ Folder '{DOCUMENT_FOLDER}' not found.")
        return

    files = [f for f in os.listdir(DOCUMENT_FOLDER) if f.lower().endswith(('.pdf', '.docx'))]
    print(f"📂 Found {len(files)} documents to process.\n")
    print("-" * 50)

    total_chunks = 0

    for filename in files:
        file_path = os.path.join(DOCUMENT_FOLDER, filename)
        safe_base_name = os.path.splitext(filename)[0].replace(" ", "_")
        
        try:
            if filename.lower().endswith('.pdf'):
                combined_text = extract_pdf(file_path)
            elif filename.lower().endswith('.docx'):
                combined_text = extract_docx(file_path)

            if not combined_text or not combined_text.strip():
                print(f"⚠️ Warning: {filename} is completely unreadable, even with Vision OCR.")
                continue

            chunks = text_splitter.split_text(combined_text)
            chunk_count = len(chunks)
            total_chunks += chunk_count
            
            for i, chunk in enumerate(chunks):
                chunk_filename = f"{safe_base_name}_chunk_{i+1}.txt"
                with open(os.path.join(CHUNKS_FOLDER, chunk_filename), "w", encoding="utf-8") as f:
                    f.write(chunk)
            
            print(f"✅ {filename} --> Saved {chunk_count} chunks.")
            
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")

    print("-" * 50)
    print(f"🎯 EXTRACTION COMPLETE: Saved a total of {total_chunks} text files.")

if __name__ == "__main__":
    run_chunking_and_saving()