import streamlit as st
import pytesseract
from PIL import Image
import fitz  # PyMuPDF
import io
import zipfile
import tempfile
import os
from pathlib import Path

st.set_page_config(page_title="OCR App (Images, PDFs, ZIP)")
st.title("OCR App — Images, PDFs, ZIP")

SUPPORTED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
SUPPORTED_DOC_EXT = {".pdf"}  # can add more later

def ocr_pil_image(img: Image.Image) -> str:
    """Return OCR text for a PIL image"""
    return pytesseract.image_to_string(img)

def process_pdf_bytes(pdf_bytes: bytes, source_name: str):
    """Convert PDF bytes to images and OCR each page. Returns list of (PIL image, text, label)."""
    texts = []
    images_and_texts = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = ocr_pil_image(img)
        label = f"{source_name} - Page {page_num+1}"
        images_and_texts.append((img, text, label))
        texts.append(f"--- {label} ---\n{text}\n")
    doc.close()
    return images_and_texts, "\n".join(texts)

def process_image_bytes(img_bytes: bytes, name: str):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    text = ocr_pil_image(img)
    label = name
    return [(img, text, label)], f"--- {label} ---\n{text}\n"

def extract_from_zipfile_bytes(zip_bytes: bytes, tmpdir: str):
    """Extract files from zip bytes into tmpdir and return list of file paths extracted."""
    extracted = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(tmpdir)
        for info in zf.infolist():
            if not info.is_dir():
                extracted.append(os.path.join(tmpdir, info.filename))
    return extracted

def walk_and_process(paths):
    """Process supported files and return images+texts and combined text."""
    all_images_texts = []
    all_text_parts = []
    for p in paths:
        ext = Path(p).suffix.lower()
        try:
            if ext in SUPPORTED_IMAGE_EXT:
                with open(p, "rb") as f:
                    imgs_txt, combined = process_image_bytes(f.read(), os.path.basename(p))
                all_images_texts.extend(imgs_txt)
                all_text_parts.append(combined)

            elif ext in SUPPORTED_DOC_EXT:
                with open(p, "rb") as f:
                    imgs_txt, combined = process_pdf_bytes(f.read(), os.path.basename(p))
                all_images_texts.extend(imgs_txt)
                all_text_parts.append(combined)

            else:
                continue
        except Exception as e:
            all_text_parts.append(f"Failed to process {p}: {e}\n")
    return all_images_texts, "\n".join(all_text_parts)

# File uploader
uploads = st.file_uploader(
    "Upload images, PDFs, or ZIP files",
    type=["png", "jpg", "jpeg", "pdf", "zip"],
    accept_multiple_files=True
)

if not uploads:
    st.info("Upload one or more files (images, pdfs, or zip).")
else:
    for uploaded in uploads:
        st.markdown(f"### Processing: **{uploaded.name}**")
        ext = Path(uploaded.name).suffix.lower()

        imgs_texts = []
        combined_text = ""

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                if ext == ".zip":
                    try:
                        extracted_paths = extract_from_zipfile_bytes(uploaded.read(), tmpdir)
                    except zipfile.BadZipFile:
                        st.error(f"{uploaded.name} is not a valid zip file.")
                        continue
                    imgs_texts, combined_text = walk_and_process(extracted_paths)

                elif ext == ".pdf":
                    pdf_bytes = uploaded.read()
                    imgs_texts, combined_text = process_pdf_bytes(pdf_bytes, uploaded.name)

                elif ext in SUPPORTED_IMAGE_EXT:
                    img_bytes = uploaded.read()
                    imgs_texts, combined_text = process_image_bytes(img_bytes, uploaded.name)

                else:
                    st.warning(f"Unsupported file type: {ext}. Skipping.")
                    continue

                # Display results
                if imgs_texts:
                    for img, text, label in imgs_texts:
                        st.image(img, caption=label)
                        st.subheader(f"Extracted Text — {label}")
                        st.text(text)

                if combined_text.strip() == "":
                    combined_text = f"(No text detected in {uploaded.name})\n"

                # Download combined text
                bname = Path(uploaded.name).stem
                txt_filename = f"{bname}_ocr.txt"
                st.download_button(
                    label=f"Download OCR for {uploaded.name}",
                    data=combined_text.encode("utf-8"),
                    file_name=txt_filename,
                    mime="text/plain"
                )

            except Exception as e:
                st.error(f"Error processing {uploaded.name}: {e}")
