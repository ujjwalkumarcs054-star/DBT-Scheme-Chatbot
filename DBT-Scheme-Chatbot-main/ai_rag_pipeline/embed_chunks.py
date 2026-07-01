import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

CHUNK_FOLDER = "chunks"
EMBEDDING_FOLDER = "embeddings"

documents = []
os.makedirs(
    EMBEDDING_FOLDER,
    exist_ok=True
)

for file in os.listdir(CHUNK_FOLDER):

    if file.endswith(".txt"):

        file_path = os.path.join(
            CHUNK_FOLDER,
            file
        )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            chunk = f.read()

        embedding = model.encode(chunk)

        embedding_file = file.replace(
            ".txt",
            ".npy"
        )

        save_path = os.path.join(
            EMBEDDING_FOLDER,
            embedding_file
        )

        np.save(
            save_path,
            embedding
        )

        # Extract metadata
        scheme_name = file.split("_chunk_")[0]

        # Add metadata to list
        documents.append({
            "scheme_name": scheme_name,
            "file_name": file,
            "chunk_text": chunk,
            "embedding_file": embedding_file
        })

# Save metadata AFTER loop ends
with open(
    "documents.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        documents,
        f,
        indent=4,
        ensure_ascii=False
    )

    print(
            f"Saved embedding: {embedding_file}"
        )