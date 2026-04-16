import os
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

# ---------- Clients ----------
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("rag-portfolio")

# ---------- Embed the Query ----------
def get_embedding(text):
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

# ---------- Retrieve Relevant Chunks ----------
def retrieve(query, top_k=3):
    query_embedding = get_embedding(query)
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    return results.matches

# ---------- Generate Answer ----------
def generate_answer(query, chunks):
    context = "\n\n".join([
        f"[{c.metadata['source']}]: {c.metadata['text']}"
        for c in chunks
    ])

    prompt = f"""You are a helpful assistant. Use only the context below to answer the question.
If the answer is not in the context, say "I don't have that information."

Context:
{context}

Question: {query}
Answer:"""

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content

# ---------- Main ----------
if __name__ == "__main__":
    print("RAG Pipeline Ready. Type 'quit' to exit.\n")

    while True:
        query = input("Your question: ").strip()
        if query.lower() == "quit":
            break
        if not query:
            continue

        chunks = retrieve(query)
        answer = generate_answer(query, chunks)

        print(f"\nAnswer: {answer}")
        print("\nSources used:")
        for c in chunks:
            print(f"  - {c.metadata['source']} (score: {c.score:.3f})")
        print()