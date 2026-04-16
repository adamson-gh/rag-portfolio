import os
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# ---------- Clients ----------
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# ---------- Sample Documents ----------
documents = [
    {
        "id": "doc1",
        "title": "Company Refund Policy",
        "text": (
            "Our refund policy allows customers to return products within 30 days of purchase. "
            "Items must be unused and in original packaging. Digital products are non-refundable. "
            "To request a refund, contact support@example.com with your order number. "
            "Refunds are processed within 5-7 business days back to the original payment method."
        )
    },
    {
        "id": "doc2",
        "title": "Shipping Information",
        "text": (
            "We offer three shipping options: standard (5-7 days), express (2-3 days), and overnight. "
            "Standard shipping is free on orders over $50. Express shipping costs $9.99. "
            "Overnight shipping costs $24.99 and must be placed before 2pm EST. "
            "We ship to all 50 US states and 30 international countries. "
            "Tracking numbers are emailed within 24 hours of dispatch."
        )
    },
    {
        "id": "doc3",
        "title": "Membership Benefits",
        "text": (
            "Premium members receive 20% off all orders and free express shipping. "
            "Membership costs $9.99 per month or $89 per year. "
            "Members get early access to sales and new product launches. "
            "The membership can be cancelled at any time with no cancellation fee. "
            "Points earned as a member can be redeemed for store credit at a rate of 100 points per $1."
        )
    }
]

# ---------- Chunk Documents ----------
def chunk_text(text, chunk_size=100, overlap=20):
    """Split text into overlapping word chunks."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

# ---------- Embed Text ----------
def get_embedding(text):
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

# ---------- Create Pinecone Index ----------
INDEX_NAME = "rag-portfolio"
DIMENSION = 1536  # text-embedding-3-small output size

existing_indexes = [i.name for i in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    print(f"Creating index '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print("Index created.")
else:
    print(f"Index '{INDEX_NAME}' already exists.")

index = pc.Index(INDEX_NAME)

# ---------- Embed and Upsert ----------
vectors = []

for doc in documents:
    chunks = chunk_text(doc["text"])
    print(f"Processing '{doc['title']}' → {len(chunks)} chunk(s)")
    
    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        vector_id = f"{doc['id']}_chunk{i}"
        vectors.append({
            "id": vector_id,
            "values": embedding,
            "metadata": {
                "text": chunk,
                "source": doc["title"]
            }
        })

index.upsert(vectors=vectors)
print(f"\n✅ Done. {len(vectors)} vectors upserted to Pinecone.")