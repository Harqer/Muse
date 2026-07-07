import os
import sys

keywords = ["Gemma 4", "Muon", "bfloat16", "Audio Flamingo", "curriculum", "Table 12"]

def try_extract():
    # Check what packages are available
    for pkg in ['pypdf', 'pdfplumber', 'fitz']:
        try:
            __import__(pkg)
            print(f"Found package: {pkg}")
        except ImportError:
            print(f"Not found: {pkg}")

    # Let's try to extract using pypdf
    try:
        import pypdf
        reader = pypdf.PdfReader("/home/shaolin/Muse/music.pdf")
        print(f"Total pages: {len(reader.pages)}")
        for idx, page in enumerate(reader.pages):
            text = page.extract_text()
            matched = [k for k in keywords if k.lower() in text.lower()]
            if matched:
                print(f"--- Page {idx+1} matches: {matched} ---")
                # Print text around matches or print the entire text if relevant
                lines = text.split('\n')
                for line in lines:
                    if any(k.lower() in line.lower() for k in keywords):
                        print(f"  Line: {line.strip()}")
    except Exception as e:
        print(f"Error with pypdf: {e}")

    # Let's try fitz
    try:
        import fitz
        doc = fitz.open("/home/shaolin/Muse/music.pdf")
        print(f"Fitz total pages: {len(doc)}")
        for idx in range(len(doc)):
            page = doc[idx]
            text = page.get_text()
            matched = [k for k in keywords if k.lower() in text.lower()]
            if matched:
                print(f"--- Fitz Page {idx+1} matches: {matched} ---")
                lines = text.split('\n')
                for line in lines:
                    if any(k.lower() in line.lower() for k in keywords):
                        print(f"  Line: {line.strip()}")
    except Exception as e:
        print(f"Error with fitz: {e}")

if __name__ == '__main__':
    try_extract()
