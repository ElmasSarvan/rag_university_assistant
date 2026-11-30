import os
import glob
import chromadb
import cohere
from dotenv import load_dotenv

try:
    from src.parser import extract_and_chunk_pdf
except ImportError:
    from parser import extract_and_chunk_pdf

load_dotenv()


class UniversityRetriever:
    def __init__(self, persist_directory: str = "chroma_db"):
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY bulunamadı! .env dosyasını kontrol edin.")

        self.co = cohere.ClientV2(api_key=api_key)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="university_docs",
            metadata={"hnsw:space": "cosine"}
        )

    def index_documents(self, data_dir: str = "data"):
        """data/ klasöründeki henüz indekslenmemiş PDF dosyalarını vektör veritabanına kaydeder."""
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Veri klasörü bulunamadı: {data_dir}")

        pdf_files = sorted(glob.glob(os.path.join(data_dir, "*.pdf")))
        if not pdf_files:
            print(f"{data_dir} klasöründe hiç PDF dosyası bulunamadı.")
            return

        # Daha önce indekslenmiş dosya isimlerini kontrol et
        existing_data = self.collection.get(include=["metadatas"])
        existing_sources = {
            meta["source"]
            for meta in existing_data.get("metadatas", [])
            if meta and "source" in meta
        }

        print(f"Veritabanında zaten {len(existing_sources)} dosya kayıtlı.")
        new_files = [f for f in pdf_files if os.path.basename(f) not in existing_sources]
        print(f"Yeni indekslenecek dosya sayısı: {len(new_files)}")

        for file_idx, pdf_path in enumerate(new_files, 1):
            filename = os.path.basename(pdf_path)
            print(f"[{file_idx}/{len(new_files)}] İşleniyor: {filename}")

            chunks = extract_and_chunk_pdf(pdf_path)
            if not chunks:
                continue

            texts = [c["text"] for c in chunks]
            metadatas = [{"source": c["source"], "page": c["page"]} for c in chunks]
            ids = [f"{filename}_p{c['page']}_c{i}" for i, c in enumerate(chunks)]

            # Cohere multilingual embedding modeli ile vektörleştirme
            response = self.co.embed(
                texts=texts,
                model="embed-multilingual-v3.0",
                input_type="search_document",
                embedding_types=["float"]
            )
            embeddings = response.embeddings.float_

            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )

        total_chunks = self.collection.count()
        print(f"\nToplam kayıtlı parça sayısı: {total_chunks} ({len(pdf_files)}/{len(pdf_files)} dosya tamamlandı!)")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Kullanıcı sorgusuna anlamsal olarak en yakın belge parçalarını getirir."""
        if not query or not query.strip():
            raise ValueError("Arama sorgusu boş olamaz.")

        response = self.co.embed(
            texts=[query],
            model="embed-multilingual-v3.0",
            input_type="search_query",
            embedding_types=["float"]
        )
        query_embedding = response.embeddings.float_[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_docs = []
        if results and results.get("documents") and results["documents"][0]:
            for text, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                similarity_score = round(1 - dist, 4)
                retrieved_docs.append({
                    "text": text,
                    "source": meta.get("source", "Bilinmeyen Kaynak"),
                    "page": meta.get("page", 1),
                    "score": similarity_score
                })

        return retrieved_docs

    def get_all_document_names(self) -> list[str]:
        """Veritabanında indekslenmiş tüm benzersiz PDF dosya adlarını döndürür."""
        all_data = self.collection.get(include=["metadatas"])
        sources = {
            meta["source"]
            for meta in all_data.get("metadatas", [])
            if meta and "source" in meta
        }
        return sorted(sources)


if __name__ == "__main__":
    retriever = UniversityRetriever()
    retriever.index_documents("data")