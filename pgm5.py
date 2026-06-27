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
# Sentence Chunking
# -----------------------------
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


chunks = sentence_chunks(document)

# -----------------------------
# Build Chroma Collection
# -----------------------------
client = chromadb.Client()

collection = client.create_collection(
    name="cited_rag"
)

collection.add(
    documents=chunks,
    embeddings=embed_model.encode(chunks).tolist(),
    ids=[f"c_{i}" for i in range(len(chunks))]
)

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
                (
                    "Answer using ONLY the provided context. "
                    "If the answer is not in the context, "
                    "say exactly: I don't have that information."
                )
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
# RAG with Citations
# -----------------------------
def rag_with_citations(question):

    results = collection.query(
        query_embeddings=embed_model.encode(
            [question]
        ).tolist(),
        n_results=3
    )

    used_chunks = results["documents"][0]

    context = "\n\n".join(
        f"- {chunk}"
        for chunk in used_chunks
    )

    prompt = f"""
Context:
{context}

Question:
{question}

Answer:
"""

    answer = generate_answer(prompt)

    return answer, used_chunks

# -----------------------------
# Display Output
# -----------------------------
def display(question, answer, sources):

    print(f"Question: {question}")

    print("\nAnswer:")
    print(answer)

    print(f"\nSources used ({len(sources)}):")

    for i, source in enumerate(sources, start=1):
        print(f"[{i}] {source}")

    print("\n" + "=" * 60 + "\n")

# -----------------------------
# Test Questions
# -----------------------------
questions = [
    "Who created Python and when?",
    "What is Python used for?",
    "What libraries exist for deep learning?",
    "What is the capital of Pakistan?",
]

for question in questions:

    answer, sources = rag_with_citations(question)

    display(
        question,
        answer,
        sources
    )