"""
app.py - Streamlit application for Laptop Category Classification

Run:
    streamlit run app.py

Behavior:
 - Loads model.pkl (trained pipeline). If not found, prompts user to run train_model.py
 - Accepts user input for laptop specs and predicts category (Gaming, Editing, Office, Pelajar)
 - Shows prediction probabilities and simple visualizations
"""
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

MODEL_PATH = "model.pkl"

st.set_page_config(page_title="Laptop Category Recommender", layout="centered")

st.title("Rekomendasi Kategori Laptop")
st.markdown("""
Aplikasi ini memprediksi kategori laptop berdasarkan spesifikasi yang Anda masukkan.
Kategori: **Gaming**, **Editing**, **Office**, **Pelajar**
""")

# Load model
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        st.warning(f"Gagal memuat model: {e}")
else:
    st.warning("Model belum ditemukan. Jalankan `python train_model.py` untuk membuat model (menggunakan sample dataset).")

# Sidebar - user inputs
st.sidebar.header("Masukkan Spesifikasi Laptop")
company = st.sidebar.selectbox("Merk", ["Asus","Acer","Lenovo","Dell","HP","MSI","Apple","Other"])
inches = st.sidebar.slider("Ukuran layar (inci)", 11.0, 17.0, 15.6, step=0.1)
cpu = st.sidebar.selectbox("CPU", ["i3","i5","i7","i9","Ryzen 3","Ryzen 5","Ryzen 7","Other"])
ram = st.sidebar.slider("RAM (GB)", 4, 64, 8, step=4)
gpu = st.sidebar.selectbox("GPU", ["Integrated","GTX 1650","RTX 3050","RTX 3060","RTX 3070","Intel","AMD","Other"])
memory = st.sidebar.selectbox("Storage Type", ["256 SSD","512 SSD","1 TB SSD","1 TB HDD","512 HDD","Other"])
price = st.sidebar.number_input("Harga (Euro) - perkiraan", min_value=100.0, max_value=10000.0, value=700.0, step=1.0)

if st.sidebar.button("Prediksi Kebutuhan"):
    input_df = pd.DataFrame([{
        "Company": company,
        "Inches": inches,
        "CPU": cpu,
        "RAM_GB": ram,
        "GPU": gpu,
        "Memory": memory,
        "Price_euros": price
    }])
    st.subheader("Spesifikasi Input")
    st.write(input_df)

    if model is None:
        st.error("Model belum tersedia. Silakan jalankan `python train_model.py` di folder ini untuk membuat model.")
    else:
        pred = model.predict(input_df)[0]
        st.success(f"Kategori yang diprediksi: **{pred}**")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_df)[0]
            classes = model.classes_
            prob_df = pd.DataFrame({"class": classes, "probability": probs})
            prob_df = prob_df.sort_values("probability", ascending=False).reset_index(drop=True)
            st.subheader("Probabilitas Prediksi")
            st.table(prob_df)
        # Simple explanation: compare against training averages if possible
        st.markdown("**Penjelasan singkat:**")
        st.write(f"Model menggunakan kombinasi fitur merk, CPU, RAM, GPU, storage, dan harga untuk menentukan kategori.\nKategori Gaming cenderung memiliki GPU diskrit dan harga lebih tinggi; Editing memerlukan RAM/CPU besar; Office/Pelajar umumnya menggunakan integrated GPU atau harga lebih rendah.")
else:
    st.write("Isi spesifikasi di sidebar lalu klik **Prediksi Kebutuhan**.")

# Optional: show sample data if available
if st.checkbox("Tampilkan contoh dataset sample"):
    if os.path.exists("sample_synthetic_laptops.csv"):
        df = pd.read_csv("sample_synthetic_laptops.csv")
        st.write(df.head(20))
    else:
        st.write("Sample dataset tidak ditemukan.")
