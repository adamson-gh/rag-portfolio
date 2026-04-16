\# RAG Pipeline — Portfolio Project



A minimal Retrieval-Augmented Generation (RAG) pipeline built in Python using OpenAI and Pinecone.



\## What It Does



1\. \*\*Ingests\*\* documents by chunking and embedding them with OpenAI

2\. \*\*Stores\*\* embeddings in a Pinecone serverless vector database

3\. \*\*Retrieves\*\* the most relevant chunks for a given user query

4\. \*\*Generates\*\* a grounded answer using GPT-4o-mini



\## Stack



\- Python 3.13

\- OpenAI API (`text-embedding-3-small` + `gpt-4o-mini`)

\- Pinecone Serverless (cosine similarity, 1536 dimensions)



\## Setup



1\. Clone the repo

2\. Create and activate a virtual environment:

```bash

&#x20;  python -m venv venv

&#x20;  venv\\Scripts\\activate  # Windows

```

3\. Install dependencies:

```bash

&#x20;  pip install openai pinecone python-dotenv

```

4\. Create a `.env` file with your keys:

OPENAI\_API\_KEY=sk-...

PINECONE\_API\_KEY=...



\## Usage



\*\*Ingest documents:\*\*

```bash

python ingest.py

```



\*\*Run the query interface:\*\*

```bash

python query.py

```



\## Example



Your question: What does a premium membership cost?

Answer: A premium membership costs $9.99 per month or $89 per year.

Sources used:



Membership Benefits (score: 0.625)

Shipping Information (score: 0.303)

Company Refund Policy (score: 0.184)

