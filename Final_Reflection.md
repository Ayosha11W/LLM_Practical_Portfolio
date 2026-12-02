Final Reflection: Natural Language Processing, Large Language Models & Generative AI

Course: PUSL 3205 – Large Language Models and Generative AI  
Scope: Synthesis of Laboratory Practicals (Labs 01, 03, 04, 05, 06) and Group Product Development Activity (BiteBack)[cite: 2, 3, 4, 5, 6, 7]


1. Overview & Progression

This final reflection synthesizes five laboratory practicals and a collaborative AI product-development activity covering the progression from traditional statistical Natural Language Processing (NLP) to neural sequence modeling, parameter-efficient fine-tuning, Retrieval-Augmented Generation (RAG), and LLM-assisted product design[cite: 2, 3, 4, 5, 6, 7].

| Module / Activity | Core Focus | Key Tools & Models | Primary Outcome / Metric |
| :--- | :--- | :--- | :--- |
| Lab 01 | Sentiment classification using BOW, TF-IDF, and classical ML | Python, Pandas, CountVectorizer, TfidfVectorizer, Logistic Regression, Linear SVM | Logistic Regression achieved 80.33% accuracy (Linear SVM: 78.67%) across 3,000 UCI reviews[cite: 7] |
| Lab 02 | LLM-assisted product ideation & concept design | ChatGPT (product-development partner) | Conceptualized BiteBack, a campus food-waste reduction and surplus-sharing app[cite: 2] |
| Lab 03 | Character-level Tiny Transformer from scratch | PyTorch, Hugging Face datasets, NumPy, Matplotlib, TinyStories | 435,546 parameters; validation loss 1.4939 and perplexity 4.4546 over 3,000 steps[cite: 6] |
| Lab 04 | Parameter-efficient fine-tuning (4-bit QLoRA / LoRA) | Google Colab (Tesla T4), transformers, peft, trl (SFTTrainer), bitsandbytes, `Qwen/Qwen2.5-0.5B-Instruct | Trained 0.8826% of parameters (4,399,104 / 498,431,872) on 40 Q&A pairs for restaurant support[cite: 5] |
| Lab 05 | End-to-end RAG architecture & grounding | Python, LangChain, ChromaDB, embeddings, chat/completion LLMs | Modular pipeline (ingest.py, rag_pipeline.py, app.py) with 42 chunks chunk_size=1000, overlap=200)[cite: 4] |
| Lab 06 | Local offline RAG ("University PDF Assistant") | Ollama (qwen3-embedding:0.6b, llama3.2:3b), PyMuPDF, ChromaDB, Streamlit | 38 chunks from 15 PDF pages; SHA-256 deduplication and temperature=0 grounding[cite: 3] |


2. Technical Journey Across Labs & Activities

Lab 01: Sentiment Analysis Using Traditional Machine Learning

Using the 3,000-review UCI Sentiment Labelled Sentences dataset (Amazon, IMDb, and Yelp; balanced at 1,500 positive and 1,500 negative reviews), text was normalized via lowercasing, punctuation/non-alphanumeric removal, and whitespace cleanup before an 80/20 stratified split[cite: 7]. Comparing Bag of Words (ngram_range=(1, 2)) and TF-IDF representations alongside Logistic Regression and Linear SVM showed that while both models classified clear polar statements reliably, binary sentiment classifiers struggle with neutral phrasing (e.g., classifying *"The service was okay, nothing special but not awful either." as negative)[cite: 7].

Lab 02: BiteBack – Save Food, Share Happiness

Applying an LLM as a product-development partner shaped BiteBack, a conceptual campus application designed to curb student food waste and improve meal affordability through a Smart Food Tracker, AI Leftover Recipe Generator, Campus Food Sharing listings, Quick Food Reservation, and Food Saver Rewards[cite: 2]. While ChatGPT accelerated brainstorming, feature structuring, user-journey mapping, and mock-up screen planning, human judgment remained essential for enforcing food-safety boundaries, moderation, privacy, and realistic verification rather than treating AI outputs as authoritative[cite: 2].

Lab 03: Developing a Tiny Transformer Language Model

Moving to neural architectures in PyTorch on a subset of TinyStories (5,000 training and 500 validation stories), a 90-character vocabulary (stoi/itos) and shifted next-character sequences (block_size=128, batch_size=32) were built to train a 2-layer, 4-head decoder-style Transformer (n_embd=128`, 435,546 parameters) with causal masking, residual connections, layer normalization, and AdamW[cite: 6]. Training from step 0 to 2,900 reduced validation loss to 1.4939 (perplexity 4.4546), producing recognizable words and sentence shapes from "Once upon a time", though limited coherence reflected the small dataset and compact model capacity[cite: 6].

Lab 04: Fine-Tuning an LLM Using LoRA/QLoRA

To adapt Qwen/Qwen2.5-0.5B-Instruct for a fictional restaurant customer-support domain ("Food Paradise") on a Tesla T4 GPU (14.56 GB VRAM), 40 Q&A pairs were formatted with the model's chat template and trained via 4-bit NF4 quantization (BitsAndBytesConfig) and LoRA adapters (r=8, lora_alpha=16) using SFTTrainer [cite: 5]. Resolving an initial BFloat16 / FP16 precision mismatch by setting fp16=False and bf16=True allowed training to complete smoothly while updating only **0.8826%** of parameters[cite: 5]. Across eight unseen test questions, the fine-tuned model gave shorter, domain-aligned answers than the base model, yet still invented details not present in the training set (such as corporate catering and anniversary arrangements)[cite: 5].

Lab 05 & Lab 06: Retrieval-Augmented Generation (RAG) & Local Deployment

Labs 05 and 06 reinforced separating offline document ingestion from online retrieval and grounded generation across modular scripts (ingest.py, rag_pipeline.py, and app.py) using chunk_size=1000 and chunk_overlap=200 to preserve cross-boundary context[cite: 3, 4]. Lab 06 extended this into a fully local, offline University PDF Assistant powered by Ollama (qwen3-embedding:0.6b and llama3.2:3b), PyMuPDF metadata extraction, persistent ChromaDB storage, SHA-256 session deduplication in Streamlit, and temperature=0 prompt constraints that explicitly instruct the model to abstain when answers are absent from the PDFs[cite: 3].



3. Cross-Cutting Reflections & Key Takeaways

Data Quality & Scope Govern Model Behavior: Whether training TF-IDF classifiers on 3,000 reviews, a tiny character Transformer on 5,000 stories, or a 0.5B model on 40 Q&A examples, limited or narrow data directly constrains generalization and nuance[cite: 5, 6, 7].

Grounding Beats Unconstrained Generation: Fine-tuning shifts style and domain tone, but can still produce unsupported claims; RAG pipelines with explicit context boundaries and low/zero temperature provide stronger factual traceability for document-based tasks[cite: 3, 4, 5].

Systems Engineering Matters as Much as Model Choice:** Hardware constraints (VRAM and FP16/BF16 compatibility), chunk size and overlap trade-offs, local service dependencies, and deduplication safeguards determine whether an AI prototype runs reliably in practice[cite: 3, 4, 5, 6].

Human Oversight Remains Central: Across technical pipelines and product design, LLMs are most effective as accelerators when paired with evaluation, safety rules, and human accountability[cite: 2, 3, 4, 5].