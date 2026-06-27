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
embed_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# -----------------------------
# Overlapping Chunking
# -----------------------------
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
            chunks.append(
                ". ".join(group) + "."
            )

    return chunks


# -----------------------------
# Load and Index Document
# -----------------------------
def load_and_index(filepath):

    with open(
        filepath,
        "r",
        encoding="utf-8"
    ) as f:

        text = f.read()

    chunks = overlapping_chunks(
        text,
        n=3,
        overlap=1
    )

    client = chromadb.Client()

    collection = client.create_collection(
        name="interactive_rag"
    )

    embeddings = embed_model.encode(
        chunks
    ).tolist()

    ids = [
        f"c_{i}"
        for i in range(len(chunks))
    ]

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )

    return collection, len(chunks)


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
# Ask Question
# -----------------------------
def ask(question, collection):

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
# Main Program
# -----------------------------
collection, total_chunks = load_and_index(
    "knowledge.txt"
)

print(
    f"\nLoaded knowledge.txt - {total_chunks} chunks indexed.\n"
)

print(
    "Ask questions. Type 'quit' to exit.\n"
)

while True:

    question = input("Q: ").strip()

    if not question:
        continue

    if question.lower() == "quit":
        print("\nGoodbye!")
        break

    answer, sources = ask(
        question,
        collection
    )

    print(f"\nA: {answer}\n")

    print("Sources:")

    for i, source in enumerate(
        sources,
        start=1
    ):

        print(
            f"[{i}] {source[:120]}..."
        )

    print()