import os
import chromadb
from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# -----------------------------
# Load API Key
# -----------------------------
load_dotenv()

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# -----------------------------
# Embedding Model
# -----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Document
# -----------------------------
document = """
Python was created by Guido van Rossum and first released in 1991.
It is an interpreted, high-level, general-purpose programming language.
Python's design philosophy emphasises code readability and simplicity.
It supports multiple programming paradigms including procedural, object-oriented, and functional programming.
Python has a large standard library and an active community.
It is widely used in web development, data science, machine learning, and automation.
The name Python comes from the BBC television show Monty Python's Flying Circus.
Python 2 reached end of life in 2020 and Python 3 is the current standard.
Popular Python frameworks include Django and Flask for web development.
NumPy, Pandas, and Scikit-learn are widely used for data science work.
TensorFlow and PyTorch are the dominant libraries for deep learning in Python.
Python is consistently ranked as one of the most popular programming languages in the world.
""".strip()

# -----------------------------
# Chunking Strategies
# -----------------------------
def fixed_size_chunks(text, chunk_size=200):
    return [
        text[i:i + chunk_size]
        for i in range(0, len(text), chunk_size)
    ]


def sentence_chunks(text, n=3):
    sentences = [
        s.strip()
        for s in text.replace("\n", " ").split(".")
        if s.strip()
    ]

    return [
        ". ".join(sentences[i:i+n]) + "."
        for i in range(0, len(sentences), n)
    ]


def overlapping_chunks(text, n=3, overlap=1):
    sentences = [
        s.strip()
        for s in text.replace("\n", " ").split(".")
        if s.strip()
    ]

    step = n - overlap
    chunks = []

    for i in range(0, len(sentences), step):
        group = sentences[i:i+n]

        if group:
            chunks.append(". ".join(group) + ".")

    return chunks


# -----------------------------
# Build Chroma Collection
# -----------------------------
def build_rag(chunks, collection_name):

    client = chromadb.Client()

    collection = client.create_collection(
        name=collection_name
    )

    embeddings = embed_model.encode(chunks).tolist()

    ids = [
        f"c_{i}"
        for i in range(len(chunks))
    ]

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )

    return collection


# -----------------------------
# Generate Answer
# -----------------------------
def generate_answer(prompt):

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content":
                "Answer using ONLY the provided context. "
                "If the answer is not in the context, "
                "say exactly: I don't have that information."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()


# -----------------------------
# RAG Query
# -----------------------------
def rag_answer(question, collection):

    results = collection.query(
        query_embeddings=embed_model.encode(
            [question]
        ).tolist(),
        n_results=3
    )

    chunks = results["documents"][0]

    context = "\n\n".join(
        f"- {chunk}"
        for chunk in chunks
    )

    prompt = f"""
Context:
{context}

Question:
{question}

Answer:
"""

    answer = generate_answer(prompt)

    return answer, chunks


# -----------------------------
# Strategies
# -----------------------------
strategies = {
    "Fixed-size (200 chars)": (
        fixed_size_chunks(document, chunk_size=200),
        "fixed_chunks"
    ),

    "Sentence (3 per chunk)": (
        sentence_chunks(document, n=3),
        "sentence_chunks"
    ),

    "Overlapping (3 sent, overlap 1)": (
        overlapping_chunks(document, n=3, overlap=1),
        "overlap_chunks"
    ),
}

# -----------------------------
# Question
# -----------------------------
question = "What libraries are used for deep learning in Python?"

print(f"\nQuestion: {question}\n")
print("=" * 60)

# -----------------------------
# Compare Strategies
# -----------------------------
for strategy_name, (chunks, collection_name) in strategies.items():

    collection = build_rag(
        chunks,
        collection_name
    )

    answer, used_chunks = rag_answer(
        question,
        collection
    )

    print(f"\nStrategy: {strategy_name}")
    print(f"Chunks Created: {len(chunks)}")

    print("\nAnswer:")
    print(answer)

    print("\nTop Retrieved Chunk:")
    print(used_chunks[0][:120] + "...")

    print("\n" + "-" * 60)