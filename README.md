# Arabic RAG Chatbot

A student project exploring the retrieval stage of an Arabic retrieval-augmented generation (RAG) chatbot using the ARCD (Arabic Reading Comprehension Dataset).

## Technologies

Python, Jupyter notebooks, Hugging Face Datasets and Transformers, Sentence Transformers, NumPy, Matplotlib, scikit-learn, and local Qdrant. The retrieval embedding model is `intfloat/multilingual-e5-small`; exploratory notebooks also use an AraBERT tokenizer and multilingual MiniLM embeddings.

## Current progress

The notebooks cover dataset exploration, Arabic text preprocessing, tokenization, multilingual embeddings, chunking, Qdrant integration, semantic retrieval, and document-level retrieval evaluation with Recall@K and MRR@5. The project is under development. LLM integration and answer generation have not been implemented.

## Project structure

```text
notebooks/          Five notebooks, numbered 01 to 05
data/               Local datasets, embeddings, and Qdrant database (ignored)
README.md
requirements.txt
.gitignore
```

The local `src/` folder is currently empty and is not tracked by Git.

## Installation

Use Python 3.11. The notebooks currently use absolute paths under `D:/arabic-rag-chatbot`; clone to that location to run them unchanged. In PowerShell:

```powershell
git clone https://github.com/Abo-AL-Yaseen/arabic-rag-chatbot.git D:/arabic-rag-chatbot
cd D:/arabic-rag-chatbot
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/processed | Out-Null
```

Open the notebooks in VS Code with the Python and Jupyter extensions, and select `.venv` as the Python kernel. Internet access is needed for the initial dataset and model downloads.

## Run the notebooks

Run each notebook's cells from top to bottom in this order:

1. `notebooks/arcd_exploration_01.ipynb` — download and explore `hsseinmz/arcd`.
2. `notebooks/arabic_preprocessing_02.ipynb` — preprocess Arabic text and save `data/processed/arcd_preprocessed/`.
3. `notebooks/arabic_tokenization_03.ipynb` — explore AraBERT tokenization and text lengths.
4. `notebooks/arabic_embeddings_04.ipynb` — generate E5 embeddings, chunk long contexts, and save the four passage/embedding `.npy` files under `data/processed/`.
5. `notebooks/qdrant_retrieval_05.ipynb` — create and populate `data/qdrant_db/`, run semantic searches, and evaluate retrieval on ARCD validation questions.

These steps regenerate the excluded datasets, embeddings, and Qdrant database. Dataset and model caches are downloaded automatically. Close any other notebook kernel using the same Qdrant database before opening it again.
