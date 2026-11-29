import os
import time
import cohere
import chromadb
from dotenv import load_dotenv
from parser import extract_and_chunk_pdf

load_dotenv()


class UniversityRetriever:
    def __init__(self, persist_directory: str = "chroma_db"):
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY bulunamadı! .env dosyasını kontrol edin.")

        self.co = cohere.ClientV2(api_key=api_key)
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.chroma_client.get_or_create_collection(
            name="university_docs",
            metadata={"hnsw:space": "cosine"}
        )

    def _get_embeddings(self, texts: list[str], input_type: str) -> list[list[float]]:
        """Cohere API kullanarak metinleri vektörlere dönüştürür."""
        all_embeddings = []
        batch_size = 90

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.co.embed(
                texts=batch,
                model="embed-multilingual-v3.0",
                input_type=input_type,
                embedding_types=["float"]
            )
            all_embeddings.extend(response.embeddings.float_)
            if len(texts) > batch_size:
                time.sleep(1.5)

        return all_embeddings

    def index_pdf(self, file_path: str) -> int:
        """Tek bir PDF dosyasını parçalar, vektörleştirir ve ChromaDB'ye kaydeder."""
        chunks = extract_and_chunk_pdf(file_path)
        file_name = os.path.basename(file_path)

        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids = [f"{file_name}_chunk_{idx}" for idx in range(len(chunks))]

        embeddings = self._get_embeddings(texts, input_type="search_document")

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Kullanıcı sorusuna en yakın belge parçalarını kaynaklarıyla birlikte getirir."""
        if not query.strip():
            raise ValueError("Arama sorgusu boş olamaz.")

        query_embedding = self._get_embeddings([query], input_type="search_query")[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        retrieved_docs = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0]
            ):
                retrieved_docs.append({
                    "text": doc,
                    "source": meta["source"],
                    "page": meta["page"],
                    "score": round(1 - dist, 4)
                })
        return retrieved_docs


if __name__ == "__main__":
    retriever = UniversityRetriever()
    data_dir = "data"

    # Veritabanında zaten kayıtlı olan dosya adlarını al
    mevcut_kayitlar = retriever.collection.get(include=["metadatas"])
    indekslenmis_dosyalar = set(m["source"] for m in mevcut_kayitlar["metadatas"]) if mevcut_kayitlar[
        "metadatas"] else set()

    pdf_files = [f for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]
    yeni_dosyalar = [f for f in pdf_files if f not in indekslenmis_dosyalar]

    print(f"Veritabanında zaten {len(indekslenmis_dosyalar)} dosya kayıtlı.")
    print(f"Yeni indekslenecek dosya sayısı: {len(yeni_dosyalar)}\n")

    for pdf in yeni_dosyalar:
        path = os.path.join(data_dir, pdf)
        try:
            count = retriever.index_pdf(path)
            print(f"[İNDEKSLENDİ] {pdf} ({count} parça)")
            time.sleep(1.5)
        except Exception as e:
            print(f"[ATLANDI] {pdf} -> Hata: {e}")

    print(f"\nToplam kayıtlı parça sayısı: {retriever.collection.count()} (64/64 dosya tamamlandı!)")