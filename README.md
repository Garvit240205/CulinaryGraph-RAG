# 🍳 FlavorGraphRAG: Hybrid Knowledge Graph & Vector RAG

**FlavorGraphRAG** is a conversational AI system designed to answer complex culinary queries. Unlike standard RAG systems that rely solely on semantic similarity, this project implements a **Hybrid Retrieval** strategy. It combines a structured Knowledge Graph (NetworkX) for precise nutritional constraints and sorting, with Vector Search (FAISS) for semantic understanding and ingredient substitutions.

The system is built to be model-agnostic, currently supporting **Google Gemini** and open-source models (Llama 3, Mixtral, Gemma) via the **Groq API**.

## 🚀 Key Features

*   **Hybrid RAG Architecture:**
    *   **Knowledge Graph (KG):** Handles structured queries like *"Top 5 high-protein vegan recipes"* using NetworkX traversal and filtering.
    *   **Vector Search:** Handles unstructured queries like *"How do I make a spicy curry?"* using FAISS and SentenceTransformers.
*   **Multi-Model Support:** Seamlessly switch between models for generation and reasoning:
    *   Google Gemini (1.5 Flash/Pro)
    *   Google Gemini (2.5 Flash/Pro)
    *   Meta Llama 3.3 (via Groq)
    *   Mistral Mixtral 8x7B (via Groq)
*   **Specialized Query Routing:** An LLM-based router classifies user intent into three categories:
    1.  `kg_retrieval` (Ranking, Sorting, Filtering)
    2.  `ingredient_substitution` (Finding alternatives based on vector embedding distance)
    3.  `semantic_search` (General recipe lookup and instructions)
*   **Automated Evaluation Pipeline:** Includes a robust evaluation script (`run_evaluation.py`) that benchmarks different models using an **"LLM-as-a-Judge"** approach to measure factual consistency and response time.

## 🛠️ Tech Stack

*   **Language Models:** Google GenAI SDK, Groq Python SDK
*   **Graph Database:** NetworkX
*   **Vector Database:** FAISS
*   **Embeddings:** SentenceTransformers (`all-MiniLM-L6-v2`)
*   **Data Processing:** Pandas, NumPy

1. Build the Artifacts
Before running queries, build the Knowledge Graph and Vector Index from the source CSVs:
code
python flavorgraph_gemini_improved.py --build

2. Chat with the AI
Run the interactive mode to ask questions:
code
python flavorgraph_gemini_improved.py --ask "Top 5 low calorie recipes."


The system uses an LLM-as-a-Judge methodology.
The RAG system retrieves context and generates an answer using a specific model (e.g., Llama 3.1).
A "Judge" model (Gemini 1.5 Flash) compares the generated answer against the retrieved context.
It assigns a score (0 or 1) based on factual consistency and checks for hallucinations.
