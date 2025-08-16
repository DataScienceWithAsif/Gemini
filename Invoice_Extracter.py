from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from PIL import Image
from io import BytesIO
import os
from google import genai
from google.genai import types

# Initialize Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Convert uploaded image to JPEG bytes
def prepare_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")  # Convert to RGB
    buf = BytesIO()
    image.save(buf, format="JPEG")  # Save as JPEG
    return buf.getvalue(), "image/jpeg"

# Query Gemini 2.5 Pro Vision
def query_gemini(image_bytes, prompt):
    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text=prompt),  # ✅ updated
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
                ]
            )
        ]
    )
    return response


# Streamlit UI
st.set_page_config(page_title="Inoice Extracter")

st.title("Gemini Invoice Extractor Application")

uploaded_file = st.file_uploader("Upload an invoice image", type=["jpg", "jpeg", "png"])
prompt = st.text_input("Enter your question about the invoice:")

input_prompt=f""" 
You are an expert in understanding invoices. You will receive input images
as invoices and you will have to answer the questions
based on the input image. Question : {prompt} 
"""

if uploaded_file:
    st.image(Image.open(uploaded_file), caption="Uploaded Invoice", use_container_width=True)

if uploaded_file and prompt and st.button("Extract Info"):
    image_bytes, mime_type = prepare_image(uploaded_file)
    with st.spinner("Processing invoice..."):
        response = query_gemini(image_bytes, input_prompt)

    st.subheader("Response from Gemini:")
    if hasattr(response, "text") and response.text:
        st.write(response.text)
    else:
        st.warning("No text returned, see raw response:")
        st.json(response.to_dict())
