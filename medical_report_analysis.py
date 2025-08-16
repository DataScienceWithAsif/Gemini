from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from PIL import Image
from io import BytesIO
import os
from google import genai
from google.genai import types
from pdf2image import convert_from_bytes

# Initialize Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Convert uploaded image to JPEG bytes
def prepare_image(image_bytes):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")  # Convert to RGB
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue(), "image/jpeg"

# Convert PDF to list of JPEG bytes
def prepare_pdf(pdf_bytes):
    images = convert_from_bytes(
        pdf_bytes,
        poppler_path=r"C:\Users\ASIF\Downloads\poppler-24.08.0\Library\bin"
    )
    image_bytes_list = []
    for image in images:
        buf = BytesIO()
        image.convert("RGB").save(buf, format="JPEG")
        image_bytes_list.append(buf.getvalue())
    return image_bytes_list, "image/jpeg"

# Query Gemini 2.5 Pro Vision
def query_gemini(image_bytes, prompt):
    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text=prompt),
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
                ]
            )
        ]
    )
    return response

# Streamlit UI
st.set_page_config(page_title="Medical Report Analyzer")
st.title("Gemini Medical Report Analyzer")

uploaded_file = st.file_uploader(
    "Upload a medical report (PDF or image)", 
    type=["jpg", "jpeg", "png", "pdf"]
)
prompt = st.text_input("Enter your question about the report:")

input_prompt = f"""
You are an expert medical professional. You will receive input in the form
of medical reports (images or PDFs). Answer the questions based on the content.
Question: {prompt}
"""

if uploaded_file:
    # Read uploaded file once
    file_bytes = uploaded_file.read()

    # Display preview
    if uploaded_file.type == "application/pdf":
        st.info("PDF uploaded. Displaying first page as preview.")
        images = convert_from_bytes(
            file_bytes,
            poppler_path=r"C:\Users\ASIF\Downloads\poppler-24.08.0\Library\bin"
        )
        st.image(images[0], caption="First page of PDF", use_container_width=True)
    else:
        st.image(Image.open(BytesIO(file_bytes)), caption="Uploaded Image", use_container_width=True)

if uploaded_file and prompt and st.button("Analyze Report"):
    with st.spinner("Processing report..."):
        if uploaded_file.type == "application/pdf":
            image_bytes_list, mime_type = prepare_pdf(file_bytes)
            # Analyze first page only for simplicity
            response = query_gemini(image_bytes_list[0], input_prompt)
        else:
            image_bytes, mime_type = prepare_image(file_bytes)
            response = query_gemini(image_bytes, input_prompt)

    st.subheader("Response from Gemini:")
    if hasattr(response, "text") and response.text:
        st.write(response.text)
    else:
        st.warning("No text returned, see raw response:")
        st.json(response.to_dict())
