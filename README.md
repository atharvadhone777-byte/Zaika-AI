# 🍳 Zaika AI — Intelligent Recipe Recommendation & Cooking Assistant

Zaika AI is an AI-powered recipe recommendation and cooking assistant that helps users discover recipes using ingredients they already have in their kitchen.

Simply enter your available ingredients, and Zaika intelligently retrieves relevant recipes, ranks them based on ingredient similarity, identifies missing ingredients, suggests possible substitutions, and answers cooking-related questions through a **Retrieval-Augmented Generation (RAG) system powered by Google Gemini**.

## ✨ Project Overview

Zaika combines **Deep Learning, Semantic Search, and Generative AI** to create an intelligent cooking experience.

### Key Features

- 🤖 **AI-Powered Recipe Recommendations** — Discover relevant recipes based on available ingredients.
- 🧠 **Deep Learning-Based Retrieval** — Uses a trained Dual Encoder to generate ingredient and recipe representations.
- 🔍 **Ranked Recipe Search** — Retrieves and ranks recipes using vector similarity search.
- 🛒 **Missing Ingredient Detection** — Identifies ingredients required to complete a recipe.
- 🔄 **Ingredient Substitution** — Suggests alternative ingredients when something is unavailable.
- 💬 **Gemini-Powered RAG Chatbot** — Answers cooking questions using retrieved knowledge and Google's Gemini LLM.
- 🧬 **Semantic Retrieval** — Uses Gemini Embeddings to understand the semantic meaning of cooking-related queries.
- ⚡ **FastAPI Backend** — Provides REST APIs for recommendations and cooking assistance.
- 🎨 **React Frontend** — Interactive interface with Dark/Light mode.
- ❤️ **Recipe Favorites** — Save and revisit preferred recipes.
- 🧪 **Automated Testing** — Backend and preprocessing tests using Pytest.

---

## 🏗️ System Architecture

Zaika consists of two independent AI pipelines:

1. **Recipe Recommendation Engine:** Uses a trained Siamese Dual Encoder and FAISS for ingredient-based recipe retrieval.
2. **RAG Cooking Assistant:** Uses Google Gemini Embeddings for semantic retrieval and Gemini LLM for generating contextual responses.

### High-Level Architecture

```text
                         User
                          |
                          v
                    React Frontend
                          |
                          v
                    FastAPI Backend
                          |
              +-----------+-----------+
              |                       |
              v                       v
      Recipe Recommender         RAG Assistant
              |                       |
              v                       v
       Siamese Dual Encoder      Gemini Embeddings
              |                       |
              v                       v
        Vector Retrieval         Semantic Search
              |                       |
             FAISS              NumPy Similarity
              |                       |
              v                       v
       Ranked Recipes           Top-3 Knowledge Chunks
              |                       |
              |                       v
              |                  Gemini LLM
              |                       |
              v                       v
       Recipe Results          Contextual AI Response
              |                       |
              +-----------+-----------+
                          |
                          v
                    User Response
```

### 🧠 1. Recipe Recommendation — Deep Learning Pipeline

The recommendation engine uses a Siamese Dual Encoder architecture trained to learn meaningful representations of ingredients and recipes.

```text
             Recipe Dataset
                   |
                   v
        Data Cleaning & Preprocessing
                   |
                   v
          Ingredient Vocabulary
                   |
                   v
          Train / Validation / Test
                   |
                   v
          Siamese Dual Encoder
                   |
                   v
           Contrastive Learning
                   |
                   v
           Trained Keras Model
                   |
                   v
          Recipe Vector Generation
                   |
                   v
              FAISS Index
                   |
                   v
        Similarity-Based Retrieval
                   |
                   v
          Ranked Recipe Results
```

### 💬 2. RAG Cooking Assistant — Gemini Pipeline

The cooking assistant uses Retrieval-Augmented Generation (RAG) to provide context-aware answers to cooking-related questions.

Unlike traditional keyword-based retrieval, Zaika uses Google's Gemini Embedding model to generate dense semantic vector representations.

**RAG Workflow:**

```text
             Cooking Knowledge Base
                       |
                       v
              Knowledge Chunking
                       |
                       v
              Gemini Embeddings
                       |
                       v
              Vector Representations
                       |
                       v
              Stored Knowledge Vectors
                       |
                       |
                  User Query
                       |
                       v
              Gemini Query Embedding
                       |
                       v
              Semantic Similarity Search
                       |
                       v
               Top-3 Relevant Chunks
                       |
                       v
             Retrieved Context + Query
                       |
                       v
                 Gemini LLM
                       |
                       v
              Contextual AI Response
```

**How it works:**

1. **Knowledge Base Creation:** Cooking-related information, recipes, and ingredient substitution knowledge are converted into searchable knowledge chunks.
2. **Embedding Generation:** Gemini Embeddings converts each knowledge chunk into a dense numerical vector.
3. **Query Processing:** When a user asks a question, the query is converted into an embedding using the same embedding model.
4. **Semantic Retrieval:** NumPy-based vector similarity search identifies the three most relevant knowledge chunks.
5. **Context Construction:** The retrieved information is combined with the original user question.
6. **Response Generation:** The Gemini LLM receives the query and retrieved context and generates a natural-language response.

**Important:** The RAG pipeline uses Gemini Embeddings and NumPy-based similarity search. It does not use TF-IDF or FAISS for knowledge retrieval. FAISS is used separately in the recipe recommendation pipeline.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python, JavaScript |
| Machine Learning | TensorFlow, Keras |
| Recommendation Model | Siamese Dual Encoder |
| Vector Search | FAISS (Recipe Retrieval), NumPy (RAG Retrieval) |
| Embeddings | Google Gemini Embeddings |
| Generative AI | Google Gemini LLM |
| RAG | Retrieval-Augmented Generation |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Testing | Pytest |
| Deployment | Docker, Render, Vercel |

---

## ⚙️ Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/atharvadhone777-byte/Zaika-AI.git

cd Zaika-AI
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the backend project root.

```env
GEMINI_API_KEY=your_google_gemini_api_key

GEMINI_EMBEDDING_MODEL=gemini-embedding-2

GEMINI_LLM_MODEL=your_configured_gemini_llm_model
```

Obtain your Gemini API key from [Google AI Studio](https://aistudio.google.com/).

The embedding model is used for semantic vector generation, while the Gemini LLM handles response generation in the RAG chatbot.

### 4. Prepare the Dataset

Generate the sample dataset:

```bash
python ml/data/make_sample_dataset.py
```

For complete dataset information and preprocessing details, refer to:

```text
docs/DATASET.md
```

### 5. Prepare the ML Pipeline

Perform the following operations:

- Clean and preprocess the recipe dataset.
- Create training, validation, and testing splits.
- Build the ingredient vocabulary.
- Prepare the training data for the Siamese Dual Encoder.

### 6. Train the Recommendation Model

```bash
python -m ml.training.train --sweep --epochs 30
```

### 7. Evaluate the Model

```bash
python -m ml.evaluation.evaluate
```

### 8. Build the Recipe Index

Generate recipe embeddings and build the FAISS index:

```bash
python -m ml.inference.build_index
```

### 9. Build the RAG Knowledge Base

Generate Gemini embeddings for the cooking knowledge base and prepare the semantic retrieval store:

```bash
python -m rag.build_knowledge_base
```

**Note:** Gemini API access is required for embedding generation and RAG response generation.

---

## 🚀 Running the Application

### Start the Backend

From the project root:

```bash
uvicorn app.main:app --reload --port 8000
```

Backend URL:

```text
http://localhost:8000
```

Interactive API Documentation:

```text
http://localhost:8000/docs
```

### Start the Frontend

Open another terminal:

```bash
cd frontend

npm install
```

Create a `.env` file inside the frontend directory:

```env
VITE_API_BASE_URL=http://localhost:8000
```

Start the React development server:

```bash
npm run dev
```

Frontend URL:

```text
http://localhost:5173
```

---

## 🔌 API Documentation

Zaika provides RESTful APIs through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API and model status |
| POST | `/api/v1/recommend` | Retrieve recipes based on available ingredients |
| POST | `/api/v1/generate-recipe` | Get complete recipe details |
| POST | `/api/v1/substitute-ingredient` | Generate ingredient substitution suggestions |
| POST | `/api/v1/chat` | Ask cooking-related questions using the Gemini-powered RAG assistant |

### Example: Recipe Recommendation

**Request:**

```bash
curl -X POST http://localhost:8000/api/v1/recommend \
-H "Content-Type: application/json" \
-d '{"ingredients":["tomato","onion","garlic","rice"],"top_k":3}'
```

### Example: RAG Chatbot

**Request:**

```bash
curl -X POST http://localhost:8000/api/v1/chat \
-H "Content-Type: application/json" \
-d '{"message":"What can I use instead of butter in a cake?"}'
```

For complete API examples, refer to:

```text
docs/postman_collection.json
docs/example_responses.json
```

You can also test the endpoints using FastAPI Swagger UI:

```text
http://localhost:8000/docs
```

---

## 📊 Model Performance

The recommendation model was evaluated on the sample recipe dataset.

| Evaluation Metric | Score |
|---|---:|
| Recall@1 | 66.7% |
| Recall@5 | 81.5% |
| Recall@10 | 92.6% |
| MRR | 75.3% |

**Note:** These metrics represent the recommendation model's performance on the sample evaluation dataset. They should not be interpreted as Gemini RAG evaluation metrics.

---

## 🧪 Testing

Zaika includes automated tests for data preprocessing and backend API functionality.

Run the test suite:

```bash
pytest tests/ -v
```

---

## 📁 Project Structure

```text
Zaika-AI/
│
├── app/
│   ├── api/                 # FastAPI routes
│   ├── services/             # Backend services
│   └── main.py               # Application entry point
│
├── ml/
│   ├── data/                 # Dataset preparation
│   ├── training/             # Model training
│   ├── evaluation/           # Model evaluation
│   └── inference/            # Recipe retrieval and FAISS index
│
├── rag/
│   ├── knowledge_base.py     # Cooking knowledge preparation
│   ├── vector_store.py       # Gemini embedding-based retrieval
│   ├── build_knowledge_base.py
│   └── chatbot.py            # Gemini-powered RAG chatbot
│
├── frontend/                 # React + Vite application
├── tests/                    # Automated tests
├── notebooks/                # EDA and experiments
├── docs/                     # Documentation
├── data/                     # Dataset files
│
├── requirements.txt
└── README.md
```

---

## 🔮 Future Improvements

- Train the recommendation model on a larger recipe dataset.
- Improve recommendation quality using hard-negative mining.
- Optimize semantic retrieval for larger cooking knowledge bases.
- Introduce conversation memory for multi-turn cooking assistance.
- Add personalized recipe recommendations based on user preferences.
- Improve response quality through RAG evaluation and retrieval optimization.
- Enhance scalability and reduce API response latency.

---

## 🌐 Project Links

- **GitHub Repository:** https://github.com/atharvadhone777-byte/Zaika-AI

---

## 📄 License

This project is licensed under the MIT License.