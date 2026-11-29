import os
import pymupdf as fitz  # PyMuPDF


def extract_and_chunk_pdf(file_path: str, chunk_size: int = 1000, overlap: int = 200) -> list[dict]:
    """
    Verilen PDF dosyasını sayfa bazlı okur, temizler ve kaynak (metadata)
    bilgisiyle birlikte örtüşen (overlapping) metin parçalarına (chunk) böler.
    """
    # Hata Yönetimi 1: Dosya var mı ve uzantısı .pdf mi?
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dosya bulunamadı: {file_path}")

    if not file_path.lower().endswith(".pdf"):
        raise ValueError("Desteklenmeyen dosya formatı! Lütfen yalnızca PDF dosyası yükleyin.")

    chunks = []
    file_name = os.path.basename(file_path)

    try:
        doc = fitz.open(file_path)
    except Exception as e:
        raise RuntimeError(f"PDF dosyası açılamadı veya bozuk: {e}")

    # Boş PDF kontrolü
    if len(doc) == 0:
        raise ValueError("Yüklenen PDF dosyası boş (0 sayfa).")

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text").strip()

        # Sayfada metin yoksa (örneğin sadece taranmış resimse) atla
        if not text:
            continue

        # Gereksiz fazla boşlukları ve satır sonlarını düzenle
        clean_text = " ".join(text.split())

        # Metni belirlenen boyutta parçalara (chunk) böl (Overlap ile bağlam kopmasını önle)
        start = 0
        text_length = len(clean_text)

        while start < text_length:
            end = start + chunk_size
            chunk_text = clean_text[start:end]

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": file_name,
                    "page": page_num + 1  # İnsan okunabilirliği için sayfa 1'den başlar
                }
            })

            # Bir sonraki parça için overlap kadar geri gelerek ilerle
            start += (chunk_size - overlap)

    doc.close()

    if not chunks:
        raise ValueError("PDF içerisinden okunabilir metin çıkarılamadı (Görsel/taranmış PDF olabilir).")

    return chunks


# Tüm data/ klasörünü toplu test etmek için:
if __name__ == "__main__":
    sample_dir = "data"

    if not os.path.exists(sample_dir):
        print(f"'{sample_dir}' klasörü bulunamadı!")
    else:
        pdf_files = [f for f in os.listdir(sample_dir) if f.lower().endswith(".pdf")]

        if not pdf_files:
            print("Test için 'data/' klasörüne PDF dosyaları ekleyin.")
        else:
            toplam_chunk = 0
            basarili_dosya = 0
            hatali_dosyalar = []

            print(f"'{sample_dir}/' klasöründeki {len(pdf_files)} adet PDF kontrol ediliyor...\n")

            for pdf in pdf_files:
                test_file = os.path.join(sample_dir, pdf)
                try:
                    result = extract_and_chunk_pdf(test_file)
                    toplam_chunk += len(result)
                    basarili_dosya += 1
                    print(f"[BAŞARILI] {pdf} -> {len(result)} parça")
                except Exception as e:
                    hatali_dosyalar.append((pdf, str(e)))
                    print(f"[HATA]     {pdf} -> {e}")

            print("\n" + "=" * 50)
            print(f"ÖZET: {basarili_dosya}/{len(pdf_files)} dosya başarıyla okundu.")
            print(f"Toplam oluşturulan metin parçası (chunk): {toplam_chunk}")

            if hatali_dosyalar:
                print("\nOkunamayan (taranmış/bozuk) dosyalar:")
                for dosya, hata in hatali_dosyalar:
                    print(f" - {dosya}: {hata}")
            print("=" * 50)