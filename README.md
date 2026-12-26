# AI Resume and Job Matcher

Upload a resume as a PDF, paste a job description, and get a score for how close they are in **meaning**, not only in shared keywords.

**[Open the live demo](https://sathwikguntakala-ai-resume-job-matcher-app-mbwr8t.streamlit.app/)**. The free host puts the app to sleep when nobody uses it, so press the wake-up button and give it a few minutes.

![The app with a sample resume uploaded and a job description pasted in](docs/app.png)

## How it works

```mermaid
flowchart LR
    A[Resume PDF] --> B[Extract and<br/>clean text]
    B --> C[all-MiniLM-L6-v2<br/>384 numbers per text]
    J[Job description] --> C
    C --> D[Cosine similarity]
    D --> E[Score and rating]
```

| Score | Rating |
|---|---|
| 75 to 100% | Strong match |
| 50 to 74% | Moderate match |
| Below 50% | Low match |

The cut-offs are my own starting points. They have not been tuned against real hiring decisions.

## Run it

You need Python 3.12 or newer.

```bash
git clone https://github.com/sathwikguntakala/AI-resume-Job-matcher.git
cd AI-resume-Job-matcher
python -m venv .venv
.venv\Scripts\activate          # Windows; on Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The language model is downloaded once, on the first match. After that, your resume is processed on your own computer.

## Tests

```bash
python test_extractor.py     # PDF text extraction
python test_pipeline.py      # a matching job must score higher than an unrelated one
```

## Limits

- The model reads about the first 256 word pieces of each text, so the end of a long resume may not count.
- Scanned PDFs have no text to extract, and characters outside basic English are removed.
- A high score means similar wording and topics. It does not check years of experience or must-have skills.

## Built with

Python, Streamlit, sentence-transformers, scikit-learn and PyPDF2.

## Author

Made by **Sathwik Guntakala**. [GitHub](https://github.com/sathwikguntakala) · [LinkedIn](https://www.linkedin.com/in/sathwik-guntakala-226213411) · [Portfolio](https://sathwik-guntakala.netlify.app/)
