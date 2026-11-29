# 🎓 RAG Tabanlı Üniversite Bilgi Asistanı (Kastamonu Üni. MMF)

Kastamonu Üniversitesi Mühendislik ve Mimarlık Fakültesi (MMF) resmi belgeleri (yönergeler, akademik takvim, ders programları, 2016/2018/2021 müfredatları, staj ve İME kılavuzları) üzerinde çalışan **Retrieval-Augmented Generation (RAG)** tabanlı öğrenci bilgi asistanı.

## 🚀 Özellikler
- **PDF Veri İşleme (`src/parser.py`):** PyMuPDF kullanarak 64 resmi PDF belgesini sayfa numarası meta verisiyle temizler ve örtüşen (overlapping) parçalara ayırır.
- **Vektör Arama Motoru (`src/retriever.py`):** Cohere `embed-multilingual-v3.0` modeli ve yerel **ChromaDB** vektör veritabanı ile anlamsal belge araması yapar.
- **Kaynaklı Yanıt Üretimi (`src/generator.py`):** Cohere `command-r-08-2024` dil modeli ile halüsinasyonu önleyen sistem talimatları eşliğinde, her cevabın hangi PDF ve hangi sayfadan alındığını göstererek yanıt üretir.
- **Etkileşimli Web Arayüzü (`app.py`):** Streamlit tabanlı modern sohbet arayüzü.

## 🛠️ Kurulum ve Çalıştırma

1. **Sanal ortamı oluşturun ve aktif edin:**
   ```bash
   python -m venv venv
   .\venv\Scripts\activate