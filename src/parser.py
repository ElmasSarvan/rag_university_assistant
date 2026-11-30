import os
import pymupdf  # PyMuPDF güncel arayüzü (FutureWarning vermez)


def _extract_page_clean(page: pymupdf.Page) -> str:
    """
    Sayfada tablo yapısı varsa (müfredat, ders programı, takvim vb.)
    hücreleri tablo motoruyla okur; çok sütunlu müfredat tablolarında
    sol yarıyılları (1, 3, 5, 7) ve sağ yarıyılları (2, 4, 6, 8) birbirinden ayırır.
    """
    tables = page.find_tables()
    if tables and tables.tables:
        left_rows = []
        right_rows = []
        normal_rows = []

        for table in tables.tables:
            extracted = table.extract()
            if not extracted:
                continue

            col_count = len(extracted[0])
            # İki yarıyılın yan yana durduğu geniş müfredat tablosu (ör. 6+ sütun)
            if col_count >= 6:
                mid_col = col_count // 2
                for row in extracted:
                    left_cells = [str(c).replace("\n", " ").strip() for c in row[:mid_col] if c and str(c).strip()]
                    right_cells = [str(c).replace("\n", " ").strip() for c in row[mid_col:] if c and str(c).strip()]
                    if left_cells:
                        left_rows.append(" | ".join(left_cells))
                    if right_cells:
                        right_rows.append(" | ".join(right_cells))
            else:
                for row in extracted:
                    cells = [str(c).replace("\n", " ").strip() for c in row if c and str(c).strip()]
                    if cells:
                        normal_rows.append(" | ".join(cells))

        combined_table_text = []
        if normal_rows:
            combined_table_text.extend(normal_rows)
        if left_rows:
            combined_table_text.append("=== SOL SÜTUN (TEK YARIYILLAR: 1, 3, 5, 7) ===")
            combined_table_text.extend(left_rows)
        if right_rows:
            combined_table_text.append("=== SAĞ SÜTUN (ÇİFT YARIYILLAR: 2, 4, 6, 8) ===")
            combined_table_text.extend(right_rows)

        table_output = "\n".join(combined_table_text).strip()
        if len(table_output) > 100:
            return table_output

    # Tablo yoksa standart metin bloklarını koordinat sırasıyla oku
    blocks = page.get_text("blocks")
    text_blocks = [b for b in blocks if b[6] == 0 and b[4].strip()]
    text_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
    return "\n".join(" ".join(b[4].split()) for b in text_blocks)


def extract_and_chunk_pdf(pdf_path: str, chunk_size: int = 1200, overlap: int = 200) -> list[dict]:
    """PDF belgesini sayfa sayfa ve tablo duyarlı okuyarak örtüşmeli metin parçalarına böler."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF dosyası bulunamadı: {pdf_path}")

    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError(f"Geçersiz dosya formatı (yalnızca PDF desteklenir): {pdf_path}")

    filename = os.path.basename(pdf_path)
    chunks = []

    doc = pymupdf.open(pdf_path)
    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = _extract_page_clean(page)
            if not text.strip():
                continue

            start = 0
            text_len = len(text)
            while start < text_len:
                end = min(start + chunk_size, text_len)
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append({
                        "text": chunk_text,
                        "source": filename,
                        "page": page_num + 1
                    })
                if end == text_len:
                    break
                start += (chunk_size - overlap)
    finally:
        doc.close()

    return chunks