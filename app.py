import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. Setup Tampilan UI Streamlit
st.set_page_config(page_title="Gojek ML Sentiment", page_icon="🛵")
st.title("🛵 Aplikasi Analisis Keluhan Gojek")
st.markdown("**Dibangun menggunakan Python & Algoritma Machine Learning (Naive Bayes)**")

# 2. Fungsi melatih model ML (di-cache agar web sangat cepat)
@st.cache_resource
def train_machine_learning_model():
    # Membaca dataset
    df = pd.read_csv('GojekAppReviewV4.0.0-V4.9.3_Cleaned.csv')
    df = df.dropna(subset=['content', 'score'])
    
    # Memberikan label sentimen berdasarkan bintang/score
    def label_sentiment(score):
        if score <= 2: return 'Negatif'
        elif score == 3: return 'Netral'
        else: return 'Positif'
    df['sentiment'] = df['score'].apply(label_sentiment)
    
    # Mengambil sampel data agar proses latih cepat (2000 data)
    df_sample = df.sample(min(2000, len(df)), random_state=42)
    
    # Membuat dan melatih Model Supervised Learning (TF-IDF + Naive Bayes)
    model = make_pipeline(TfidfVectorizer(max_features=1000), MultinomialNB())
    model.fit(df_sample['content'], df_sample['sentiment'])
    
    return model, df_sample

# 3. Menjalankan Model & Menampilkan UI
try:
    with st.spinner("Sedang melatih model Machine Learning dari dataset..."):
        model, data_asli = train_machine_learning_model()
    st.success("✅ Model Machine Learning berhasil dilatih dan siap digunakan!")
    
    # Menampilkan tabel data di web
    st.subheader("📊 Preview Dataset Valid (Kaggle)")
    st.dataframe(data_asli[['userName', 'score', 'content', 'sentiment']].head(5))
    
    # 4. UI Input Solusi Program
    st.subheader("🔍 Uji Coba Deteksi Sentimen (Solusi Program)")
    st.write("Ketik ulasan atau keluhan pelanggan di bawah ini untuk diprediksi oleh mesin:")
    ulasan_baru = st.text_area("Masukkan ulasan aplikasi:")
    
    if st.button("Prediksi Sentimen"):
        if ulasan_baru:
            # Mesin memprediksi inputan user
            prediksi = model.predict([ulasan_baru])[0]
            
            if prediksi == 'Positif':
                st.success(f"Hasil Analisis Mesin: Sentimen **{prediksi}** 😃")
            elif prediksi == 'Negatif':
                st.error(f"Hasil Analisis Mesin: Sentimen **{prediksi}** 😡 (Perlu dievaluasi oleh tim developer!)")
            else:
                st.warning(f"Hasil Analisis Mesin: Sentimen **{prediksi}** 😐")
        else:
            st.warning("Tolong masukkan teks ulasan terlebih dahulu.")
            
except Exception as e:
    st.error(f"Gagal memuat dataset: {e}. Pastikan nama file CSV sudah benar.")