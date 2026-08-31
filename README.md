# AI Resume & Job Matcher 📄🔍

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-link.streamlit.app)

An advanced Natural Language Processing (NLP) web application that evaluates the alignment between a candidate's resume and a target job description. Moving beyond basic keyword matching, this tool utilizes dense vector embeddings to understand the semantic meaning and context of the text, providing a highly accurate similarity score.

**Live Demo:** https://sathwikguntakala-ai-resume-job-matcher-app-mbwr8t.streamlit.app/

## Key Features
* **Semantic Search:** Uses HuggingFace's `all-MiniLM-L6-v2` transformer model to generate dense vector representations of complex text.
* **Algorithmic Scoring:** Calculates the Cosine Similarity between the resume and job description vectors to output a precise match percentage.
* **Document Parsing:** Automatically extracts and cleans raw text data directly from uploaded PDF files.
* **Real-Time UI:** Deployed as an interactive Streamlit web application for instantaneous resume screening.

## Tech Stack
* **Language:** Python
* **Generative AI / Embeddings:** `sentence-transformers`, `torch`
* **Machine Learning:** `scikit-learn`
* **Document Processing:** `PyPDF2`
* **Web Framework:** Streamlit

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/sathwikguntakala/AI-resume-Job-matcher.git](https://github.com/sathwikguntakala/AI-resume-Job-matcher.git)
   cd AI-resume-Job-matcher
