from PyPDF2 import PdfWriter
from pdf_extractor import extract_text_from_pdf
import os

# Create a minimal test PDF or test file using raw PDF syntax
def create_sample_pdf(filename: str):
    # Minimal PDF 1.4 syntax with text stream
    content = b"""%PDF-1.4
1 0 obj
<<
  /Type /Catalog
  /Pages 2 0 R
>>
endobj
2 0 obj
<<
  /Type /Pages
  /Kids [3 0 R]
  /Count 1
>>
endobj
3 0 obj
<<
  /Type /Page
  /Parent 2 0 R
  /MediaBox [0 0 612 792]
  /Contents 4 0 R
  /Resources <<
    /Font <<
      /F1 5 0 R
    >>
  >>
>>
endobj
4 0 obj
<<
  /Length 120
>>
stream
BT
/F1 12 Tf
72 712 Td
(John Doe - Software Engineer) Tj
0 -20 Td
(Skills: Python, Machine Learning, Data Science) Tj
ET
endstream
endobj
5 0 obj
<<
  /Type /Font
  /Subtype /Type1
  /BaseFont /Helvetica
>>
endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000266 00000 n 
0000000438 00000 n 
trailer
<<
  /Size 6
  /Root 1 0 R
>>
startxref
517
%%EOF
"""
    with open(filename, "wb") as f:
        f.write(content)

if __name__ == "__main__":
    test_pdf = "sample_resume.pdf"
    create_sample_pdf(test_pdf)
    print(f"Created sample PDF: {test_pdf}")
    
    extracted = extract_text_from_pdf(test_pdf)
    print("\n--- Extracted Text ---")
    print(extracted)
    
    assert "John Doe" in extracted
    assert "Python" in extracted
    print("\nVerification Passed!")
