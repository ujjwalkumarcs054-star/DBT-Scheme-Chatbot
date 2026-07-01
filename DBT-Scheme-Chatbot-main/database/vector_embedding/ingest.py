import os
import psycopg2
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
CHUNKS_FOLDER = "Chunks"
DB_CONNECTION_STRING = "postgresql://neondb_owner:npg_hLrkQO4cF2Xg@ep-divine-term-aox99lo8.c-2.ap-southeast-1.aws.neon.tech/neondb?sslmode=require"

# ==========================================
# 2. MAIN INGESTION PIPELINE (Vanilla RAG)
# ==========================================
def run_ingestion():
    if not os.path.exists(CHUNKS_FOLDER):
        print(f"❌ Error: '{CHUNKS_FOLDER}' folder not found.")
        return

    print("🔄 Loading AI Embedding Model (all-MiniLM-L6-v2)...")
    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("🔌 Connecting to Neon Database...")
    try:
        conn = psycopg2.connect(DB_CONNECTION_STRING)
        cursor = conn.cursor()
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        return

    chunk_files = [f for f in os.listdir(CHUNKS_FOLDER) if f.endswith('.txt')]
    print(f"📂 Found {len(chunk_files)} chunks ready for vectorization.\n")
    print("-" * 50)

    insert_data = []

    # Process each chunk with a progress bar
    for filename in tqdm(chunk_files, desc="🧠 Vectorizing Chunks"):
        file_path = os.path.join(CHUNKS_FOLDER, filename)
        
        with open(file_path, "r", encoding="utf-8") as f:
            chunk_text = f.read().strip()

        if not chunk_text:
            continue

        # Generate vector embedding locally
        embedding = embedding_model.encode(chunk_text).tolist()

        # Append ONLY the raw text and the vector array
        insert_data.append((chunk_text, embedding))

    print("\n" + "-" * 50)
    print(f"🚀 Pushing {len(insert_data)} vectors to Neon Database...")

    if insert_data:
        # Target the newly cleaned table structure
        insert_query = """
            INSERT INTO dbt_schemes.scheme_pdf_chunks (chunk_text, embedding)
            VALUES %s;
        """
        try:
            execute_values(cursor, insert_query, insert_data)
            conn.commit()
            print("✅ Database commit successful!")
        except Exception as e:
            conn.rollback()
            print(f"❌ Database insert failed: {e}")
    else:
        print("⚠️ No data prepared for insertion.")

    cursor.close()
    conn.close()
    print("🎯 INGESTION COMPLETE.")

if __name__ == "__main__":
    run_ingestion()
