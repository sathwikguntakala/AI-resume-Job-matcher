import os
import re
import io
from typing import List, Union, BinaryIO
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Default model configuration
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
_cached_model = None


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """
    Retrieves or caches the SentenceTransformer model instance.
    """
    global _cached_model
    if _cached_model is None:
        _cached_model = SentenceTransformer(model_name)
    return _cached_model


def extract_text_from_pdf(pdf_source: Union[str, BinaryIO, io.BytesIO]) -> str:
    """
    Extracts text from a PDF file (path or file-like stream) using PyPDF2 and cleans it.

    :param pdf_source: File path (str) or binary file-like object (e.g., Streamlit UploadedFile).
    :return: Cleaned text extracted from the PDF as a single string.
    :raises FileNotFoundError: If the specified file path does not exist.
    :raises ValueError: If the source cannot be processed or is invalid.
    """
    if isinstance(pdf_source, str):
        if not os.path.exists(pdf_source):
            raise FileNotFoundError(f"PDF file not found at: {pdf_source}")
        if not pdf_source.lower().endswith(".pdf"):
            raise ValueError(f"Provided file is not a PDF: {pdf_source}")

    try:
        reader = PdfReader(pdf_source)
    except Exception as e:
        raise ValueError(f"Failed to read PDF source: {e}") from e

    extracted_pages = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            extracted_pages.append(page_text)

    if not extracted_pages:
        return ""

    # Combine extracted page texts
    raw_text = "\n".join(extracted_pages)

    # Clean the text:
    # 1. Replace non-breaking spaces and special whitespace characters
    cleaned_text = raw_text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    # 2. Remove non-printable control characters except standard whitespace
    cleaned_text = re.sub(r"[^\x20-\x7E\n\t]", " ", cleaned_text)
    # 3. Collapse multiple spaces and tabs into a single space
    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)
    # 4. Collapse multiple consecutive newlines into a single newline
    cleaned_text = re.sub(r"\n+", "\n", cleaned_text)
    # 5. Strip leading and trailing whitespace
    cleaned_text = cleaned_text.strip()

    return cleaned_text


def get_embeddings(texts: List[str], model_name: str = DEFAULT_MODEL_NAME) -> np.ndarray:
    """
    Converts a list of text strings (e.g., resume text and job description)
    into dense vector embeddings using the SentenceTransformer model.

    :param texts: A list of text strings to embed.
    :param model_name: The HuggingFace model identifier (default: 'all-MiniLM-L6-v2').
    :return: A 2D numpy array of shape (len(texts), embedding_dim) containing dense embeddings.
    :raises ValueError: If input is not a non-empty list of strings.
    """
    if not isinstance(texts, list) or len(texts) == 0:
        raise ValueError("Input 'texts' must be a non-empty list of strings.")

    if not all(isinstance(t, str) for t in texts):
        raise ValueError("All elements in 'texts' must be strings.")

    model = get_embedding_model(model_name)
    embeddings = model.encode(texts, show_progress_bar=False)
    return np.array(embeddings)


def calculate_similarity(
    resume_embedding: np.ndarray,
    job_description_embedding: np.ndarray
) -> float:
    """
    Calculates the cosine similarity score between the resume embedding and the
    job description embedding, converted to a percentage match.

    :param resume_embedding: Dense vector embedding of the resume (1D or 2D array).
    :param job_description_embedding: Dense vector embedding of the job description (1D or 2D array).
    :return: Percentage match rounded to two decimal places (e.g., 85.42).
    """
    # Ensure inputs are 2D arrays for cosine_similarity
    res_vec = (
        resume_embedding.reshape(1, -1)
        if resume_embedding.ndim == 1
        else resume_embedding
    )
    job_vec = (
        job_description_embedding.reshape(1, -1)
        if job_description_embedding.ndim == 1
        else job_description_embedding
    )

    similarity_matrix = cosine_similarity(res_vec, job_vec)
    score = similarity_matrix[0][0]

    # Multiply by 100 and round to two decimal places
    percentage_match = round(float(score) * 100, 2)
    return percentage_match


def match_resume_to_job(resume_text: str, job_description: str) -> float:
    """
    Convenience function that takes raw resume text and a job description string,
    generates embeddings, and computes the percentage match.

    :param resume_text: Cleaned text from the resume.
    :param job_description: Text of the target job description.
    :return: Percentage match rounded to two decimal places.
    """
    embeddings = get_embeddings([resume_text, job_description])
    return calculate_similarity(embeddings[0], embeddings[1])


if __name__ == "__main__":
    sample_resume = (
        "Experienced Software Engineer with 4+ years of building web applications, "
        "REST APIs, and machine learning pipelines in Python, FastAPI, and PyTorch."
    )
    sample_job = (
        "Seeking a Senior Python Developer with strong background in backend engineering, "
        "FastAPI, and machine learning model deployment."
    )

    print("Extracting embeddings...")
    embeddings = get_embeddings([sample_resume, sample_job])
    match_score = calculate_similarity(embeddings[0], embeddings[1])
    print(f"\nResume & Job Match Score: {match_score}%")
