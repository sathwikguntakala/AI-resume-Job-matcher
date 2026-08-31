from pdf_extractor import extract_text_from_pdf, get_embeddings, calculate_similarity, match_resume_to_job

def test_full_matcher_pipeline():
    # 1. Extract resume text from sample PDF
    pdf_path = "sample_resume.pdf"
    resume_text = extract_text_from_pdf(pdf_path)
    print("--- Extracted Resume Text ---")
    print(resume_text)

    # 2. Similar Job Description
    matching_job = (
        "Seeking a Software Engineer experienced in Python, Machine Learning, and Data Science."
    )

    # 3. Unrelated Job Description
    unrelated_job = (
        "Looking for a Culinary Chef with 5+ years of French pastry baking and kitchen management."
    )

    # 4. Calculate similarity scores
    match_score_high = match_resume_to_job(resume_text, matching_job)
    match_score_low = match_resume_to_job(resume_text, unrelated_job)

    print(f"\nMatching Job Match Score: {match_score_high}%")
    print(f"Unrelated Job Match Score: {match_score_low}%")

    assert match_score_high > match_score_low
    assert isinstance(match_score_high, float)
    print("\nAll pipeline tests passed successfully!")

if __name__ == "__main__":
    test_full_matcher_pipeline()
