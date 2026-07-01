"""
Flask API wrapper for RAG pipeline
Serves on port 8000
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import re
from datetime import datetime
import logging

app = Flask(__name__)
CORS(app)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
CHUNKS_FOLDER = "chunks"


class RAGSystem:
    def __init__(self):
        self.chunks = self.load_chunks()

    def load_chunks(self):
        """Load all text chunks into memory"""

        chunks = []

        if not os.path.exists(CHUNKS_FOLDER):
            logger.warning(
                f"Chunks folder not found at {CHUNKS_FOLDER}"
            )
            return chunks

        for file_name in os.listdir(CHUNKS_FOLDER):

            if file_name.endswith(".txt"):

                try:
                    file_path = os.path.join(
                        CHUNKS_FOLDER,
                        file_name
                    )

                    with open(
                        file_path,
                        "r",
                        encoding="utf-8"
                    ) as f:

                        content = f.read()

                        chunks.append({
                            "file": file_name,
                            "content": content
                        })

                except Exception as e:
                    logger.error(
                        f"Error loading chunk {file_name}: {e}"
                    )

        logger.info(
            f"Loaded {len(chunks)} text chunks"
        )

        return chunks

    def search_relevant_chunks(
        self,
        question,
        top_k=3
    ):
        """Simple keyword-based search"""

        question_words = question.lower().split()

        scored_chunks = []

        for chunk in self.chunks:

            content = chunk["content"].lower()

            score = sum(
                1
                for word in question_words
                if word in content
            )

            if score > 0:
                scored_chunks.append(
                    (score, chunk)
                )

        scored_chunks.sort(
            reverse=True,
            key=lambda x: x[0]
        )

        return [
            chunk
            for _, chunk in scored_chunks[:top_k]
        ]

    def generate_answer(self, question):
        """Generate clean answer"""

        relevant_chunks = self.search_relevant_chunks(
            question
        )

        if not relevant_chunks:
            return (
                "I couldn't find relevant information "
                "for your query."
            )

        # Combine chunk content
        context = "\n\n".join([
            chunk["content"][:500]
            for chunk in relevant_chunks
        ])

        # Remove page numbers
        context = re.sub(
            r'Page\s+\d+\s+of\s+\d+',
            '',
            context,
            flags=re.IGNORECASE
        )

        # Convert numbered items into bullet points
        context = re.sub(
            r'(\d+\))',
            r'\n• ',
            context
        )

        # Remove extra spaces/newlines
        context = re.sub(
            r'\s+',
            ' ',
            context
        )

        # Final cleanup
        context = context.strip()

        return context


# Initialize RAG system
rag_system = RAGSystem()


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""

    return jsonify({
        'status': 'healthy',
        'service': 'RAG Pipeline API',
        'timestamp': datetime.now().isoformat(),
        'chunks_loaded': len(rag_system.chunks)
    }), 200


@app.route('/chat', methods=['POST'])
def chat():
    """Main chat endpoint"""

    try:
        data = request.get_json()

        if not data or 'question' not in data:
            return jsonify({
                'error': 'Question field is required'
            }), 400

        question = data.get(
            'question',
            ''
        ).strip()

        if not question:
            return jsonify({
                'error': 'Question cannot be empty'
            }), 400

        logger.info(
            f"Processing question: {question[:100]}"
        )

        answer = rag_system.generate_answer(
            question
        )

        return jsonify({
            'question': question,
            'answer': answer,
            'timestamp': datetime.now().isoformat(),
            'chunks_searched': len(
                rag_system.chunks
            )
        }), 200

    except Exception as e:

        logger.error(
            f"Error processing chat request: {e}"
        )

        return jsonify({
            'error': 'Internal server error',
            'details': str(e)
        }), 500


@app.route('/schema', methods=['GET'])
def schema():
    """Get available scheme information"""

    try:

        schemes_info = {
            'total_chunks': len(
                rag_system.chunks
            ),
            'chunks': [
                {
                    'file': chunk['file'],
                    'size': len(
                        chunk['content']
                    )
                }
                for chunk in rag_system.chunks
            ]
        }

        return jsonify(
            schemes_info
        ), 200

    except Exception as e:

        logger.error(
            f"Error retrieving schema: {e}"
        )

        return jsonify({
            'error': 'Internal server error'
        }), 500


@app.route('/test', methods=['GET'])
def test():
    """Test endpoint"""

    test_question = (
        "What are the education schemes available?"
    )

    answer = rag_system.generate_answer(
        test_question
    )

    return jsonify({
        'test_question': test_question,
        'answer': answer,
        'chunks_available': len(
            rag_system.chunks
        )
    }), 200


if __name__ == '__main__':

    logger.info(
        "Starting RAG Pipeline API on port 8000..."
    )

    app.run(
        debug=True,
        host='0.0.0.0',
        port=8000
    )
