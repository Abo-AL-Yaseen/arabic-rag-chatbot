# Arabic RAG Chatbot

## Project Overview

An Arabic Retrieval-Augmented Generation (RAG) question-answering system developed as part of my NLP and AI internship at Reconess.

The project explores the complete RAG pipeline, from Arabic text preprocessing and embedding generation to vector-based retrieval, language model integration, answer generation, and evaluation.

The primary objective is to gain practical experience in building, evaluating, and analyzing NLP systems using pre-trained Transformer models.

## System Architecture

```text
User Question
      |
      v
Multilingual E5 Embedding Model
      |
      v
Qdrant Vector Database
      |
      v
Retrieved Contexts
      |
      v
Prompt Construction
      |
      v
Qwen2.5-0.5B-Instruct
      |
      v
Generated Arabic Answer
```

The system retrieves relevant information from a local knowledge base and provides it to a language model to generate context-based answers without retraining or updating model weights.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Sentence Transformers
- Qdrant
- NumPy
- Pandas
- Matplotlib
- NLTK
- Jupyter Notebook
- Git and GitHub

## Dataset

The project uses the Arabic Reading Comprehension Dataset (ARCD), available on Hugging Face.

- Training samples: 693
- Validation samples: 702
- Total samples: 1,395
- Language: Arabic

Dataset: [ARCD on Hugging Face](https://huggingface.co/datasets/hsseinmz/arcd)

## Implementation Pipeline

### 1. Dataset Exploration

- Analyzed dataset structure and content.
- Investigated missing values, duplicates, and answer alignment.
- Examined text-length distributions.
- Identified potential preprocessing challenges.

### 2. Arabic Text Preprocessing

- Removed Arabic diacritics and Tatweel.
- Normalized Alef variations.
- Cleaned unnecessary whitespace.
- Preserved original contexts and answer offsets.

### 3. Tokenization

- Explored Arabic tokenization using AraBERT.
- Investigated subword tokenization.
- Applied padding and truncation.
- Analyzed token-length distributions and model sequence limits.

### 4. Embedding Generation

Compared multilingual MiniLM and E5-small embeddings for Arabic semantic similarity.

The selected embedding model was:

`intfloat/multilingual-e5-small`

Configuration:

- Embedding dimension: 384
- Maximum sequence length: 512 tokens
- Chunk size for long contexts: 400 tokens
- Chunk overlap: 50 tokens
- Total indexed passages: 465

### 5. Vector Database and Semantic Retrieval

Qdrant was used to store embeddings, text passages, and their associated metadata.

- Collection: `arabic_rag`
- Similarity metric: Cosine Similarity
- Default retrieval configuration: Top-k = 3

User questions are converted into embeddings and compared against indexed vectors to retrieve semantically relevant passages.

### 6. Language Model Integration

The generation model used in this project is:

`Qwen/Qwen2.5-0.5B-Instruct`

Qwen was selected as an instruction-tuned, multilingual alternative to the originally proposed GPT-2 model.

The retrieved contexts, user question, and system instructions are combined into a structured prompt.

The generation pipeline uses:

- Model-specific chat templates
- Greedy decoding
- A maximum of 100 new tokens
- Output token extraction and decoding

### 7. Modular RAG Pipeline

The system was organized into four main functions:

| Function | Responsibility |
|---|---|
| `retrieve_contexts()` | Retrieve relevant passages from Qdrant |
| `build_prompt()` | Construct the context-based prompt |
| `generate_answer()` | Generate and decode the answer |
| `rag_pipeline()` | Connect all RAG components |

## Evaluation Methodology

The system was evaluated on 10 randomly selected questions from the ARCD validation dataset using a fixed random seed of 42.

The generated answers were compared against their reference answers after applying Arabic text normalization.

The following evaluation metrics were implemented:

- Exact Match (EM)
- Token-level Precision
- Token-level Recall
- Token-level F1 Score
- BLEU Score

BLEU-2 with smoothing was used for short answers, while BLEU-1 was used for single-word references.

## Evaluation Results

| Metric | Score |
|---|---:|
| Exact Match | 10.00% |
| Precision | 20.11% |
| Recall | 28.34% |
| F1 Score | 22.54% |
| BLEU | 18.60% |

Detailed evaluation results are stored in:

`results/qwen_0.5b_evaluation.csv`

The results indicate that the current system has significant limitations in answer generation and is not suitable for production use.

However, this evaluation represents a preliminary baseline based on a small sample of 10 questions rather than a comprehensive benchmark.

## Error Analysis

Several limitations were identified during evaluation:

- Incorrect or unsupported generated answers.
- Retrieval of semantically related passages that do not contain the required answer.
- Difficulty extracting precise information from Arabic contexts.
- Repetition of questions and unnecessary text generation.
- Inconsistent adherence to prompt instructions.

Increasing the number of retrieved passages did not always improve the available context. In some cases, it introduced unrelated information.

These observations demonstrate that semantic similarity alone does not guarantee answer relevance.

### Oracle Context Evaluation

To investigate whether an incorrect answer originated from retrieval or generation, an additional experiment was conducted by providing the original context directly to the language model, bypassing the retrieval stage.

| Experiment | Generated Answer |
|---|---|
| Reference Answer | Between 30 and 40 men |
| Standard RAG Pipeline | One man |
| Oracle Context | Three men |

Although the correct answer was explicitly available in the original context, the model still generated an incorrect answer.

This experiment demonstrated a generation failure in the tested example, independently of the retrieval stage.

However, it does not rule out retrieval failures in other examples.

## Hardware Constraints and Model Selection

The project was developed and executed locally using limited computational resources.

| Component | Specification |
|---|---|
| CPU | Intel Core i5, 8th Generation |
| RAM | 16 GB |
| GPU Memory | 2 GB |
| Execution Device | CPU |
| Model Precision | FP32 |

The small Qwen2.5-0.5B-Instruct model was selected to accommodate the available hardware.

Following the initial evaluation, an attempt was made to use `Qwen2.5-1.5B-Instruct` to investigate whether a larger language model could improve context understanding, instruction following, and Arabic answer generation.

However, running the larger model was not practical on the available hardware, and the experiment could not be completed successfully.

Therefore, the 0.5B model was retained as the final generation model.

Hardware constraints limited the range of models that could be evaluated. The limited capacity of the selected language model is a potential contributor to the observed performance, alongside retrieval quality and prompt design.

A successful evaluation of a larger model would be required to quantify its impact on answer quality.

## Key Findings

- RAG can provide external knowledge without updating model weights.
- Successful retrieval does not guarantee successful answer generation.
- High semantic similarity does not necessarily indicate answer relevance.
- Increasing Top-k may introduce irrelevant information.
- Prompt instructions can reduce hallucinations but cannot eliminate them.
- Text-overlap metrics do not always reflect semantic correctness.
- Hardware constraints influence model selection and experimental possibilities.

## Future Improvements

- Evaluate larger multilingual and Arabic language models.
- Explore INT8 and INT4 model quantization.
- Use GPU acceleration or cloud computing resources.
- Investigate hybrid retrieval and reranking techniques.
- Improve context selection and prompt construction.
- Introduce semantic and faithfulness evaluation metrics.
- Conduct evaluation on a larger set of questions.
- Improve response latency and memory efficiency.

## Running the Project

Use Python 3.11. Install the CPU build of PyTorch first, then install the project dependencies.

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### Configure the application

Copy `.env.example` to `.env` and set `API_KEY` to a secret of at least 32 characters. Generate a key with `python -c "import secrets; print(secrets.token_hex(32))"`. Keep `.env` local.

### Prepare the database

If you already have a local Qdrant database, set `QDRANT_PATH` to its directory and `COLLECTION_NAME` to the collection inside it. The defaults are `data/qdrant_db` and `arabic_rag`. Keep the whole directory when copying or backing up a database and stop the API or notebook that has it open first.

For a fresh clone, prepare the ARCD index from the repository root after configuring `.env`.

```bash
python -m scripts.init_db
```

The initializer downloads ARCD and multilingual E5, applies the notebook's Arabic normalization, deduplicates the training and validation contexts, chunks long passages, and stores normalized embeddings in the configured Qdrant collection. With the defaults it produces the original 465 passages. It requires an unused database path. Choose a new `QDRANT_PATH` if you want to rebuild while keeping an existing database.

To revisit the original experiments, run the numbered notebooks in order. Update the local paths in the notebooks for your machine and close any notebook Qdrant client before launching the API.

### Run with Docker Compose

Install Docker with support for Linux containers and the Compose plugin. Prepare the database on the host or use an existing one before starting the container.

```bash
docker compose up --build -d
docker compose logs -f app
curl http://localhost:8000/health
```

Compose publishes the API on `127.0.0.1:8000`. It reads settings from the shell or `.env` and mounts the host directory configured by `QDRANT_PATH` at `/app/data/qdrant_db`. Ingestion writes into that host directory. The named `hf_cache` volume retains model downloads across container restarts and rebuilds.

Allow time, internet access, and sufficient disk space and RAM for the first model download and CPU inference. The API runs with one worker because local Qdrant locks its storage directory. Close local API and notebook processes that use the same database before starting Compose. Stop the service with `docker compose down`. Keep the cache volume by omitting `--volumes`.

## Learning Outcomes

Throughout this project, I gained practical experience in:

- Arabic Natural Language Processing
- Transformer architectures
- Text preprocessing and tokenization
- Embedding model selection
- Semantic similarity and vector search
- Vector database management
- Large language model inference
- Retrieval-Augmented Generation
- Automated answer evaluation
- Experimental design and error analysis
- Hardware-aware model selection

## Conclusion

This project demonstrates the end-to-end implementation of an Arabic RAG question-answering system under limited computational resources.

Although the current model achieved modest evaluation scores, the project successfully established a functional retrieval and generation pipeline, identified key performance bottlenecks, and documented the limitations of the selected approach.

The implementation provides a foundation for future experiments with more capable language models, improved retrieval techniques, and more comprehensive evaluation.

Developed as part of my NLP and AI internship at Reconess.
