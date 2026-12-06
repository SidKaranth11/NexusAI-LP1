---Nexus AI learning phase 1 by Sidhanth Karanth---

Video link:
https://drive.google.com/file/d/1rAfMPIOHiTu3nqSt5iK8l5jMi5tUbeLO/view?usp=sharing
(sorry if its a little sloppy, you guys might have to download due to large size).

Step by step process to test:
1. Clone GitHub repository
2. Create virtual environemnt and install Python dependencies (in the requirements.txt)
3. Configure Gemini API key (your own key in a seperate .env file)
4. Creat dataset/ and add TXT documents to it.(I removed the dataset file from the repo).
5. Run python main.py --build (building vector database locally)
6. Run streamlit run app.py 
7. Ask questions and inspect citations (in local browser host)



Working flow:
TXT Documents → Ingestion → Chunking → Embeddings → FAISS Vector Database → Retrieval → Context Construction → Gemini → Answer with Citations

Technologies and applications used:
FAISS - Efficient vector similarity search

LangChain Text Splitters - Splitting documents into smaller chunks

Google Gemini API - Generating evidence-based answers

google-genai - Python SDK for communicating with Gemini

Streamlit - Web-based user interface

python-dotenv -Loading API keys from environment variables

python , numpy , git etc.

{Note: [Sn] - nth source passage label.}

Project Structure:

RAG_Research_Assistant/
│
├── app.py
├── main.py
│
├── ingestion.py
├── chunking.py
├── embeddings.py
├── vector_store.py
├── retrieval.py
├── generation.py
├── citations.py
│
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── dataset/
│   └── TXT documents
│
└── vector_db/
    └── Generated FAISS database

Note: We can run the queries in command line interface without streamlit as well(after building vector db)
ex: python main.py --question "What were the Panama Papers?"

    python main.py --question "What were the Panama Papers?" --top-k 5 (top 5 results)

    python main.py --question "How many files were included in the Panama Papers leak?" --top-k 5 --min-score 0.30 (min threshold as 0.3)

    After testing 0.5 is better for more restrictive applications , 0.35 is a good starting point.
    In my testing I found no hallucinations as long as the threshold was set accordingly.
    Higher thresholds can miss some useful supporting information and lower thresholds include some random information.
