import os
import cohere
from dotenv import load_dotenv

try:
    from src.retriever import UniversityRetriever
except ImportError:
    from retriever import UniversityRetriever

load_dotenv()


class UniversityAssistant:
    def __init__(self, persist_directory: str = "chroma_db"):
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY bulunamadı! .env dosyasını kontrol edin.")

        # 25 saniyelik zaman aşımı ekleyerek sonsuz dönmeyi engelliyoruz
        self.co = cohere.ClientV2(api_key=api_key, timeout=25.0)
        self.retriever = UniversityRetriever(persist_directory=persist_directory)

    def _prepare_context(self, question: str, top_k: int = 3):
        if not question or not question.strip():
            raise ValueError("Lütfen geçerli bir soru girin.")

        retrieved_docs = self.retriever.search(question, top_k=top_k)
        if not retrieved_docs:
            return None, []

        context_blocks = []
        unique_sources = []
        seen = set()

        for idx, doc in enumerate(retrieved_docs, 1):
            context_blocks.append(
                f"[Belge {idx} | Dosya: {doc['source']} | Sayfa: {doc['page']}]\n{doc['text']}"
            )
            source_key = (doc["source"], doc["page"])
            if source_key not in seen:
                seen.add(source_key)
                unique_sources.append({
                    "source": doc["source"],
                    "page": doc["page"],
                    "score": doc["score"],
                    "snippet": doc["text"]
                })

        # Veritabanındaki tüm belge isimlerini genel katalog olarak ekliyoruz
        all_docs = self.retriever.get_all_document_names()
        docs_catalog = ", ".join(all_docs)

        system_prompt = (
            "Sen Kastamonu Üniversitesi Mühendislik ve Mimarlık Fakültesi için geliştirilmiş resmi bir öğrenci bilgi asistanısın. "
            "Sana verilen [Belge] içeriklerine dayanarak öğrencinin sorusunu açık, net ve Türkçe olarak yanıtla.\n"
            f"VERİTABANINDAKİ MEVCUT BELGE KATALOĞU: {docs_catalog}\n"
            "KURALLAR:\n"
            "1. Sadece sana verilen belgelerdeki ve katalogdaki bilgileri kullan. Olmayan bir bilgiyi asla tahmin etme veya uydurma.\n"
            "2. Eğer sorunun cevabı verilen belgelerde yoksa 'Bu bilgi mevcut fakülte belgelerinde yer almamaktadır.' de.\n"
            "3. Farklı yıllara ait müfredat veya takvim belgeleri varsa, cevabında hangi yılın belgesine göre konuştuğunu belirt.\n"
            "4. Eğer öğrenci fakültedeki bölümleri veya genel belge kapsamını sorarsa, hem [Belge] içeriklerinden hem de yukarıdaki belge kataloğundan yararlanarak eksiksiz listele.\n"
            "5. Yanıtını maddeler halinde düzenli ve anlaşılır yaz."
        )

        context_text = "\n\n---\n\n".join(context_blocks)
        user_prompt = f"BAĞLAM BELGELERİ:\n{context_text}\n\nÖĞRENCİ SORUSU: {question}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return messages, unique_sources

    def ask(self, question: str, top_k: int = 3) -> dict:
        """Pytest ve terminal kullanımı için tek seferde tam yanıt döndürür."""
        messages, unique_sources = self._prepare_context(question, top_k=top_k)
        if not messages:
            return {
                "answer": "Üzgünüm, yüklenen üniversite belgelerinde bu soruya dair bir bilgi bulamadım.",
                "sources": []
            }

        try:
            response = self.co.chat(
                model="command-r-08-2024",
                messages=messages,
                temperature=0.2
            )
            return {
                "answer": response.message.content[0].text,
                "sources": unique_sources
            }
        except Exception as e:
            raise RuntimeError(f"Cohere API hatası: {e}")

    def ask_stream(self, question: str, top_k: int = 3):
        """Streamlit arayüzü için kelimeleri anında ekrana akıtan (streaming) metot."""
        messages, unique_sources = self._prepare_context(question, top_k=top_k)
        if not messages:
            def empty_gen():
                yield "Üzgünüm, yüklenen üniversite belgelerinde bu soruya dair bir bilgi bulamadım."
            return empty_gen(), []

        def token_generator():
            try:
                stream = self.co.chat_stream(
                    model="command-r-08-2024",
                    messages=messages,
                    temperature=0.2
                )
                for event in stream:
                    if event.type == "content-delta":
                        yield event.delta.message.content.text
            except Exception as e:
                yield f"\n\n⚠️ API Bağlantı/Limit Uyarısı: {e}"

        return token_generator(), unique_sources


if __name__ == "__main__":
    asistan = UniversityAssistant()
    sonuc = asistan.ask("Mühendislik ve Mimarlık Fakültesinde hangi bölümler var?")
    print(sonuc["answer"])