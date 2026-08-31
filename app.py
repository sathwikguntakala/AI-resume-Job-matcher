import streamlit as st
import numpy as np
from pdf_extractor import extract_text_from_pdf, get_embeddings, calculate_similarity

# Page configuration
st.set_page_config(
    page_title="AI Resume & Job Matcher",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #64748b;
        font-size: 1.05rem;
        margin-bottom: 1.8rem;
    }
    .score-card {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin-top: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    .score-high {
        background-color: #ecfdf5;
        border: 2px solid #10b981;
        color: #065f46;
    }
    .score-medium {
        background-color: #fffbeb;
        border: 2px solid #f59e0b;
        color: #92400e;
    }
    .score-low {
        background-color: #fef2f2;
        border: 2px solid #ef4444;
        color: #991b1b;
    }
    .score-number {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .score-label {
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)


def main():
    st.markdown('<div class="main-title">📄 AI Resume & Job Matcher</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Compare your PDF resume against job descriptions using dense semantic embeddings from HuggingFace.</div>',
        unsafe_allow_html=True
    )

    # Sidebar Information
    with st.sidebar:
        st.header("⚙️ Model Details")
        st.info(
            "**Architecture:** Transformer (BERT-based)\n\n"
            "**Model:** `all-MiniLM-L6-v2`\n\n"
            "**Embedding Dim:** 384\n\n"
            "**Similarity Metric:** Cosine Similarity"
        )
        st.divider()
        st.subheader("💡 Match Interpretation")
        st.write("🟢 **75% - 100%:** Strong Fit")
        st.write("🟡 **50% - 74%:** Moderate Alignment")
        st.write("🔴 **0% - 49%:** Low Match")

    # Main Form Columns
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("1. Upload Resume")
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF format)",
            type=["pdf"],
            help="Select your resume PDF to extract and analyze its contents."
        )

        if uploaded_file is not None:
            st.success(f"Uploaded: **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

    with col2:
        st.subheader("2. Job Description")
        job_description = st.text_area(
            "Paste Target Job Description",
            height=230,
            placeholder="Paste the target job requirements, skills, responsibilities, or role description here...",
            help="Enter the text of the job posting you want to match against."
        )

    st.markdown("---")

    # Action Button
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        match_button = st.button("🚀 Calculate Match Score", type="primary", use_container_width=True)

    if match_button:
        if uploaded_file is None:
            st.error("⚠️ Please upload a PDF resume before calculating the match score.")
            return

        if not job_description.strip():
            st.error("⚠️ Please paste a job description before calculating the match score.")
            return

        with st.spinner("🔍 Extracting text and computing semantic similarity..."):
            try:
                # Step 1: Text extraction
                resume_text = extract_text_from_pdf(uploaded_file)
                if not resume_text:
                    st.warning("⚠️ Could not extract text from the uploaded PDF. It might be a scanned image or empty.")
                    return

                # Step 2: Dense embeddings
                embeddings = get_embeddings([resume_text, job_description.strip()])
                resume_emb = embeddings[0]
                job_emb = embeddings[1]

                # Step 3: Cosine Similarity
                match_percentage = calculate_similarity(resume_emb, job_emb)

                # Determine rating style
                if match_percentage >= 75:
                    card_class = "score-high"
                    verdict = "🌟 Strong Match"
                    message = "Your resume demonstrates high semantic alignment with the requirements in this job posting."
                elif match_percentage >= 50:
                    card_class = "score-medium"
                    verdict = "⚡ Moderate Match"
                    message = "Your resume shares notable overlap with the role, though some relevant skills or domain terms may be missing."
                else:
                    card_class = "score-low"
                    verdict = "🔍 Low Match"
                    message = "Your resume has limited semantic overlap with this job description. Consider customizing keywords and experience."

                # Step 4: Display Results
                st.subheader("📊 Match Analysis Result")

                st.markdown(f"""
                <div class="score-card {card_class}">
                    <div class="score-number">{match_percentage}%</div>
                    <div class="score-label">{verdict}</div>
                    <p style="margin-top: 0.5rem; margin-bottom: 0;">{message}</p>
                </div>
                """, unsafe_allow_html=True)

                st.progress(min(max(match_percentage / 100.0, 0.0), 1.0))

                # Detailed Previews & Stats
                col_stat1, col_stat2, col_stat3 = st.columns(3)
                with col_stat1:
                    st.metric("Resume Word Count", f"{len(resume_text.split()):,} words")
                with col_stat2:
                    st.metric("Job Description Word Count", f"{len(job_description.split()):,} words")
                with col_stat3:
                    st.metric("Embedding Dimension", f"{embeddings.shape[1]} vectors")

                with st.expander("📄 View Extracted Resume Text"):
                    st.text_area("Extracted Resume Content", resume_text, height=200, disabled=True)

                with st.expander("💼 View Cleaned Job Description"):
                    st.text_area("Job Description Content", job_description.strip(), height=200, disabled=True)

            except Exception as e:
                st.error(f"❌ An error occurred during processing: {e}")


if __name__ == "__main__":
    main()
