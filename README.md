# Mystical Fortune Teller: Modular RAG & LoRA Fine-Tuned Llama 3 8B Assistant

> **Project by:** Shaheen, MS-AI and Intelligent Systems, Atlas University, Turkey.
> **Custom LLMs & RAG:** A Retrieval-Augmented Generation (RAG) Project.
> **Architecture**: Modular RAG (Sentence-Transformers Vector Index) + Fine-Tuned QLoRA Generator (Llama 3 8B Instruct).
> **Interface**: Interactive Gradio Chat GUI.

---

## 📌 1. Project Abstract & Motivation

Standard Large Language Models (LLMs) often struggle with domain-specific tasks where factual accuracy and specialized persona delivery must coexist. In fortune-telling and tarot readings, a naive model either hallucinating card attributes or generating dry, generic explanations fails to provide an engaging user experience.

This project implements a **Modular RAG + Parameter-Efficient Fine-Tuning (PEFT/LoRA)** hybrid architecture:
1. **Factual Grounding via RAG**: Decouples factual card attribute lookup (upright/reversed card meanings, keywords, symbolism) using dense vector embeddings (`all-MiniLM-L6-v2`) and similarity search.
2. **Persona Adaptation via QLoRA**: Fine-tunes a **Llama 3 8B Instruct** base model using 4-bit Low-Rank Adaptation (QLoRA) to adopt a dramatic, theatrical fortune-teller (*Falci*) persona without altering the underlying base model weights.
3. **End-to-End Pipeline**: Combines retrieved card context with an Alpaca instruction template to produce grounded, atmospheric fortune readings delivered through an interactive **Gradio Chat GUI**.

---

## 🏗️ 2. End-to-End System Architecture

```
                                 ┌─────────────────────────────────┐
                                 │   Factual Tarot Dataset (CSV)   │
                                 └────────────────┬────────────────┘
                                                  │
                                                  ▼ (Chunking & Embedding)
                                 ┌─────────────────────────────────┐
                                 │ SentenceTransformer (MiniLM-L6) │
                                 └────────────────┬────────────────┘
                                                  │
                                                  ▼
┌─────────────────┐             ┌─────────────────────────────────┐
│ User Chat Query ├────────────►│ FAISS / Cosine Vector Search DB │
└────────┬────────┘             └────────────────┬────────────────┘
         │                                       │
         │                                       ▼
         │                      ┌─────────────────────────────────┐
         └─────────────────────►│ Augmented Alpaca Prompt Context │
                                └────────────────┬────────────────┘
                                                 │
                                                 ▼
                                ┌─────────────────────────────────┐
                                │ Llama 3 8B Instruct + QLoRA     │
                                │ Target Modules: ['q_proj','v_proj']
                                └────────────────┬────────────────┘
                                                 │
                                                 ▼
                                ┌─────────────────────────────────┐
                                │   Interactive Gradio Chat GUI   │
                                └─────────────────────────────────┘
```

---

## ⚙️ 3. Training & LoRA Hyperparameter Specifications

The fine-tuning configuration follows the parameter standards established in the course lectures:

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Base Model** | `unsloth/llama-3-8b-Instruct-bnb-4bit` | 4-bit NormalFloat (NF4) quantized Llama 3 8B |
| **LoRA Rank ($r$)** | `8` | Dimension of low-rank decomposition matrices |
| **LoRA Alpha ($\alpha$)** | `16` | Scaling factor for LoRA adapter weights |
| **LoRA Dropout** | `0.05` | Dropout probability for LoRA layers |
| **Target Modules** | `['q_proj', 'v_proj']` | Target query and value attention projection layers |
| **Learning Rate** | `0.0003` ($3 \times 10^{-4}$) | Optimizer learning rate |
| **Micro Batch Size** | `4` | Per-device batch size during forward pass |
| **Gradient Accumulation** | `32` | Steps before optimizer step (Effective Batch Size = 128) |
| **Sequence Cutoff** | `256` tokens | Maximum sequence length |
| **Epochs** | `3` | Total training passes through dataset |
| **Prompt Template** | `Alpaca` | Structured Instruction / Input / Response format |

---

## 📂 4. Repository Structure

```
├── README.md                   # Complete Academic Documentation & Setup Guide
├── LICENSE                     # MIT License
├── main.py                     # Full Pipeline Script (RAG, LoRA Fine-Tuning & Gradio UI)
├── requirements.txt             # Python Package Dependencies
└── .gitignore                  # Git Ignore Specifications
```

---

## 🚀 5. Installation & Execution Guide

### Prerequisites
* **NVIDIA GPU** with at least 12 GB VRAM (e.g., NVIDIA T4 on Google Colab or Kaggle).
* Python **3.10+**

### Step-by-Step Execution on Google Colab
1. Open a new Google Colab notebook and set the hardware accelerator to **T4 GPU** (`Runtime > Change runtime type > T4 GPU`).
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the complete pipeline script:
   ```bash
   python main.py
   ```
4. Once training completes (~2-3 minutes on T4 GPU), click the generated **`.gradio.live`** public link in the cell output to open the interactive chat interface.

---

## 🧪 6. Verification & Testing

### Interactive Evaluation
* **Factual Accuracy**: Test prompts such as `"Career reading for: The Fool and The Sun"` to confirm that the generated reading incorporates the retrieved upright/reversed card attributes.
* **Persona Alignment**: Confirm that the generated output rephrases factual card details into an atmospheric, dramatic fortune-teller voice (*Falci*) rather than generic text.

### Modular Fallback Design
* **Vector Indexing**: Automatically detects whether `faiss-cpu`/`faiss-gpu` is available. If unavailable, seamlessly falls back to a high-performance **NumPy cosine similarity search** across the 78 card vector representations.
* **VRAM Safety**: Integrates memory clearing (`torch.cuda.empty_cache()`) and explicit GPU placement (`device_map={"": 0}`) to prevent CUDA Out-Of-Memory (OOM) errors during model loading.

---

## 📚 7. References
1. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks**: Lewis et al.
2. **LoRA: Low-Rank Adaptation of Large Language Models**: Hu et al., 2021.
3. **Llama 3 Model Family**: Meta AI, 2024.

---

## 📄 8. License
This project is open-source software licensed under the [MIT License](LICENSE).
