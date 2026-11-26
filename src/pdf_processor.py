import pymupdf


def extract_and_chunk_pdf(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Extracts text from a PDF and splits it into overlapping chunks with metadata."""
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    chunks = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text("text").strip()
        if not text:
            continue

        page_number = page_index + 1
        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "id": f"{filename}_p{page_number}_c{start}",
                        "text": chunk_text,
                        "source": filename,
                        "page": page_number,
                    }
                )

            if end >= text_length:
                break
            start += chunk_size - chunk_overlap

    doc.close()
    return chunks