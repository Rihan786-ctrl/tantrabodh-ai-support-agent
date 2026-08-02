# Tantrabodh AI Engineer Internship - Local-First Support Agent Network

## Overview
This repository contains a locally hosted, Retrieval-Augmented Generation (RAG) AI support agent built for the Tantrabodh AI Engineer Internship assessment. The application uses a graph-based orchestration framework (LangGraph) to classify queries, retrieve documentation, generate accurate responses, and verify its own output without relying on any external or remote language-model APIs.

## Architecture & Graph Responsibilities
The graph workflow strictly separates deterministic code from model reasoning and executes four primary responsibilities:

1. **Triage:** The LLM classifies incoming requests as `answerable`, `requires clarification`, `requires escalation`, or `out of scope`. This conditional node routes the graph, bypassing retrieval for out-of-scope or vague questions.
2. **Retrieval:** Uses a locally running Hugging Face embedding model to search the local document chunks stored in an in-memory ChromaDB vector store.
3. **Response Generation:** Instructs the local LLM to formulate a response based *only* on the retrieved context and strictly bind it to the required JSON schema using Pydantic structured outputs.
4. **Verification:** Evaluates if the generated response adhered to the rules (e.g., ensuring `answerable` queries actually generated source citations). If verification fails, it injects explicit feedback into the graph state and routes back to the generation node for a retry. If it fails the maximum number of retries, it triggers a safe failure (escalation) to prevent an infinite loop.

## Hardware & Models
To run effectively entirely locally, this project was engineered around specific hardware constraints.

**Hardware Used & Minimum Requirements:**
* **CPU:** Intel/AMD CPU (No dedicated GPU/VRAM used)
* **RAM:** 8GB RAM
* **OS:** Windows / Linux / macOS

**Exact Models & Revisions Used:**
1. **Text Generation:** `qwen2.5:3b` (Qwen 2.5 3B Instruct) loaded via Ollama. 
   * *Load time:* ~2-5 seconds
   * *Response latency:* ~10-20 seconds (CPU inference)
2. **Embeddings/Retrieval:** `all-MiniLM-L6-v2` loaded natively via Hugging Face (`langchain-huggingface`). 
   * *Load time:* < 1 second
   * *Response latency:* < 1 second

> **Note:** Model selection was a deliberate hardware-aware trade-off. Loading a 7B+ parameter model natively via `transformers` exceeds the 8GB RAM constraint, causing system crashes. Using Ollama for generation (GGUF quantization) and Hugging Face for embeddings explicitly fulfills the assessment requirements while maintaining system stability.

## Installation & Setup Instructions
After the initial setup and model downloads, this application runs entirely offline.

### 1. Install Ollama and Pull the Model
Ensure [Ollama](https://ollama.com/) is installed and running in the background on your system.
```bash
ollama pull qwen2.5:3b
2. Set Up the Python Environment
Bash
python -m venv venv

# Activate on Windows:
.\venv\Scripts\activate

# Activate on Mac/Linux:
source venv/bin/activate
3. Install Dependencies
Bash
pip install langchain langchain-ollama langgraph pydantic chromadb langchain-huggingface sentence-transformers
4. Run the Agent
Ensure the knowledge_base folder containing the Markdown documents is in the root directory. Run the main script:

Bash
python main.py
Outputs are automatically formatted to the required schema and saved to final_submission_output.json.

Required Test Cases Implemented
The main.py file can be tested against the following assignment criteria by modifying the test_input variable:

Directly answerable: "Can a read-only user create API credentials?"

Result: Successfully routes to retrieval and cites the correct permissions document.

Requires information from two documents: "My scheduled exports stopped after I changed my workspace timezone. What should I check?"

Result: Successfully pulls sources from both the Timezone and Scheduled Exports documentation.

Ambiguous/Requires clarification: "How do I fix the error?"

Result: Triage correctly identifies the ambiguity, skips retrieval, and prompts the user for details.

Out-of-scope request: "Write a refund for my subscription."

Result: Triage flags as out of scope, generates a safe refusal, and flags requires_human: true.

Fails verification (Retry Loop):

Result: The graph explicitly tests if the sources array is populated for answerable queries. If the model fails to format the nested array, the verification node injects textual feedback ("CRITICAL FEEDBACK:...") into the state and loops back to the generation node.

AI Usage Disclosure
In accordance with the assignment guidelines, AI coding assistants were used during development. Specifically, an AI was utilized as an interactive partner to:

Troubleshoot character-encoding bugs within LangChain's document loader on Windows.

Architect the LangGraph state definitions and construct the retry-loop logic for the Verification node.

Refine few-shot prompting and Pydantic field configurations to force the local 3B model to strictly adhere to the required JSON schema output.

All architecture decisions, technical trade-offs, and final code integrations were independently engineered and verified.