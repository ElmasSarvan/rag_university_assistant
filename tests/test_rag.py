import os
import sys
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from parser import extract_and_chunk_pdf
from retriever import UniversityRetriever
from generator import UniversityAssistant


def test_parser_invalid_file_raises_error():
    """Olmayan bir PDF yolu verildiğinde FileNotFoundError fırlatmalı."""
    with pytest.raises(FileNotFoundError):
        extract_and_chunk_pdf("data/olmayan_belge.pdf")


def test_parser_non_pdf_raises_error(tmp_path):
    """PDF uzantılı olmayan dosya verildiğinde ValueError fırlatmalı."""
    fake_file = tmp_path / "deneme.txt"
    fake_file.write_text("Merhaba dünya", encoding="utf-8")
    with pytest.raises(ValueError):
        extract_and_chunk_pdf(str(fake_file))


def test_retriever_empty_query_raises_error():
    """Boş arama sorgusu verildiğinde ValueError fırlatmalı."""
    retriever = UniversityRetriever(persist_directory="chroma_db")
    with pytest.raises(ValueError):
        retriever.search("   ")


def test_retriever_returns_relevant_documents():
    """Geçerli bir soruda veritabanından en az 1 belge ve kaynak metadata dönmeli."""
    retriever = UniversityRetriever(persist_directory="chroma_db")
    results = retriever.search("İşletmede Mesleki Eğitim İME şartları nelerdir?", top_k=3)
    assert len(results) > 0
    assert "source" in results[0]
    assert "page" in results[0]


def test_assistant_end_to_end_response():
    """Uçtan uca soru-cevap akışının metin ve kaynak listesi döndürdüğünü doğrular."""
    assistant = UniversityAssistant(persist_directory="chroma_db")
    result = assistant.ask("İME haftada kaç saat yapılır?", top_k=3)
    assert isinstance(result["answer"], str)
    assert len(result["answer"]) > 20
    assert len(result["sources"]) > 0