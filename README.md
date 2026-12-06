# 🏦 AI-Powered Banking Customer Support System

An AI-powered banking customer support application that combines **Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), FAISS, and Large Language Models (LLMs)** to understand banking queries, assess potential fraud risk, retrieve relevant policy information, and generate customer-friendly responses.

The application also provides suggested actions for human support representatives through an interactive Streamlit chatbot.

---

## 📌 Project Overview

Traditional banking customer support systems often require customers to navigate multiple support channels to resolve their issues.

This project aims to simplify that process by developing an AI-powered support assistant that can:

- Understand customer queries using intent classification.
- Identify the relevant banking category.
- Retrieve relevant historical resolutions and policy information.
- Assess fraud risk using rule-based logic.
- Generate contextual responses using an LLM.
- Suggest appropriate actions for human support representatives.

The system is designed as a **decision-support application**. It does not directly perform banking transactions or modify customer accounts.

---

## 🎯 Key Features

### 1. Intent Classification
- Uses Sentence Transformers (MiniLM) to generate sentence embeddings.
- Uses a Linear Support Vector Machine (SVM) for intent classification.
- Classifies customer queries into four categories:
  - Account Access
  - Fraud/Unauthorized
  - KYC
  - Loan

### 2. Retrieval-Augmented Generation (RAG)
- Uses FAISS for efficient similarity-based retrieval.
- Retrieves relevant historical resolution documents.
- Retrieves relevant banking policy information.
- Uses category-based retrieval to improve relevance.

### 3. Fraud Risk Assessment
- Implements rule-based fraud risk assessment.
- Identifies potential credential compromise and account takeover indicators.
- Evaluates reported transaction amounts against the supplied project policy.
- Classifies risk into:
  - Low
  - Medium
  - High
  - Needs Human Review

### 4. LLM-Based Response Generation
- Uses Llama 3.2 (1B) through Ollama.
- Generates empathetic customer-facing responses.
- Uses retrieved information to provide contextual guidance.
- Includes safety restrictions to avoid claiming that banking actions have been completed.

### 5. Suggested Support Actions
Provides suggested actions for human support representatives based on the customer's issue and risk assessment.

### 6. Interactive Streamlit Application
- Chat-based customer interface.
- One-response-per-query interaction.
- Suggested actions displayed within the AI response.
- Separate analysis dashboard.
- Risk-level indicators.
- Retrieved resolution and policy documents.
- Reset Chat functionality.

---

## 🛠️ Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| NLP Embeddings | Sentence Transformers |
| Embedding Model | MiniLM |
| Intent Classification | Linear SVM |
| Vector Database | FAISS |
| Language Model | Llama 3.2 (1B) |
| LLM Runtime | Ollama |
| Backend | Python |
| Frontend | Streamlit |
| Model Serialization | Joblib, Pickle |

---

## 🏗️ System Architecture

```text
             Customer Query
                    |
                    v
          Input Validation
                    |
                    v
          Intent Classification
             MiniLM + SVM
                    |
                    v
          Predicted Category
                    |
          +---------+---------+
          |                   |
          v                   v
   Resolution Retrieval   Policy Retrieval
       FAISS                  FAISS
          |                   |
          +---------+---------+
                    |
                    v
            Risk Assessment
              Rule-Based
                    |
                    v
          Retrieved Context
                    |
                    v
          LLM Response Generation
              Llama 3.2
                    |
          +---------+---------+
          |                   |
          v                   v
    Customer Response   Suggested Actions
          |                   |
          +---------+---------+
                    |
                    v
             Streamlit UI
                    |
          +---------+---------+
          |                   |
          v                   v
       Chat Window      Analysis Results
```

---

## 📂 Project Structure

```text
p5/
│
├── data/
│   ├── policies/
│   │   ├── fraud_handling_policy.txt
│   │   ├── kyc_policy.txt
│   │   ├── loan_processing_policy.txt
│   │   └── refund_dispute_policy.txt
│   │
│   ├── processed/
│   │
│   ├── 01_support_tickets.csv
│   ├── 02_transactions.csv
│   └── 04_qa_pairs.json
│
├── models/
│
├── notebooks/
│   ├── saved_model/
│   │   ├── minilm_embedding_model/
│   │   ├── minilm_svm.pkl
│   │   └── label_mapping.pkl
│   │
│   ├── vector_store/
│   │   ├── policy_faiss.index
│   │   └── policy_metadata.pkl
│   │
│   ├── 01_EDA.ipynb
│   └── Intent Classification - Inference.ipynb
│
├── src/
│   ├── __init__.py
│   └── pipeline.py
│
├── vector_store/
│   ├── policy_faiss.index
│   └── policy_metadata.pkl
│
├── app.py
├── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone <[https://github.com/UmeshReddy27/AI-Banking-Customer-Support-System](https://github.com/UmeshReddy27/AI-Banking-Customer-Support-System)>
cd p5
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Download and install Ollama:

https://ollama.com/

Download the required language model:

```bash
ollama pull llama3.2:1b
```

Make sure Ollama is running before starting the application.

### 5. Verify Project Artifacts

Ensure the following artifacts are available:

- `notebooks/saved_model/minilm_embedding_model/`
- `notebooks/saved_model/minilm_svm.pkl`
- `notebooks/saved_model/label_mapping.pkl`
- `vector_store/policy_faiss.index`
- `vector_store/policy_metadata.pkl`

---

## ▶️ Running the Application

From the project root directory, activate the virtual environment and execute:

```bash
streamlit run app.py
```

Streamlit will launch the application in your browser.

---

## 🧪 Testing the Pipeline

To test the backend independently:

```bash
python test_pipeline.py
```

The test script evaluates customer queries across different banking categories and checks the predicted category, risk assessment, generated response, and suggested support actions.

---

## 📊 Risk Assessment

The project implements rule-based risk assessment using the supplied fraud-handling policy and historical dataset mappings.

| Risk Level | Description |
|---|---|
| Low | Lower-risk issue under the supplied project rules |
| Medium | Requires support-team review |
| High | Requires immediate human review |
| Needs Human Review | Insufficient information or retrieval confidence |

Risk assessment is intended for project demonstration and does not represent a validated real-world banking fraud detection system.

---

## 🔐 Safety Considerations

- The system does not directly execute banking operations.
- It does not claim that refunds, account blocks, or credential resets have been completed.
- Customers are reminded never to share their PIN, OTP, CVV, password, or full card details.
- Uncertain cases are directed for human review.
- Retrieved historical resolutions are examples, not guaranteed outcomes.
- The included policy documents and datasets are project-provided materials and should not be treated as verified banking regulations.

---

## ⚠️ Limitations

- Intent classification is limited to the four trained categories.
- Retrieval quality depends on the available knowledge documents and policy data.
- Risk assessment uses predefined rules and historical dataset mappings.
- LLM responses may vary and require human oversight.
- The application is a prototype and is not connected to live banking systems.

---

## 🚀 Future Enhancements

- Expand the knowledge base with additional banking policies.
- Improve retrieval accuracy with larger and more diverse datasets.
- Add multilingual customer support.
- Introduce conversation history and session management.
- Integrate secure banking APIs in a controlled environment.
- Add monitoring and evaluation dashboards.
- Improve automated testing with a larger independent test dataset.

---

## 👨‍💻 Project Objective

The objective of this project is to demonstrate how NLP, semantic search, Retrieval-Augmented Generation, rule-based decision logic, and LLMs can be integrated into a practical banking customer support application.

**Built using Python, NLP, RAG, FAISS, LLMs, and Streamlit.**
