import os
import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder

# --- Cek file model dan data ---
if not os.path.exists('model_uas.pkl'):
    st.error("File model 'model_uas.pkl' tidak ditemukan. Pastikan file sudah ada di folder aplikasi.")
    st.stop()

if not os.path.exists('C:/Users/HP/OneDrive/Documents/MODERN PREDICTION & MACHINE LEARNING/UAS/onlinefoods.csv'):
    st.error("File data 'onlinefoods.csv' tidak ditemukan. Pastikan file sudah ada di folder aplikasi.")
    st.stop()

# --- Load model dan data ---
model = joblib.load('model_uas.pkl')
data = pd.read_csv('C:/Users/HP/OneDrive/Documents/MODERN PREDICTION & MACHINE LEARNING/UAS/onlinefoods.csv')

# --- Kolom yang digunakan untuk prediksi (sesuaikan dengan datasetmu) ---
required_columns = [
    'Age', 'Gender', 'Marital Status', 'Occupation',
    'Monthly Income', 'Educational Qualifications',
    'Family size', 'latitude', 'longitude', 'Pin code'
]

# Pastikan hanya pakai kolom yg diperlukan
data = data[required_columns]

# --- Buat label encoder untuk tiap kolom kategorikal ---
label_encoders = {}
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = data[col].astype(str)  # pastikan string
    le.fit(data[col])
    data[col] = le.transform(data[col])
    label_encoders[col] = le

# --- Scaling untuk fitur numerik ---
scaler = StandardScaler()
numeric_features = ['Age', 'Family size', 'latitude', 'longitude', 'Pin code']
data[numeric_features] = scaler.fit_transform(data[numeric_features])

# --- Fungsi preprocessing input user ---
def preprocess_input(user_input):
    # Buat dict untuk DataFrame input user
    processed_input = {col: [user_input.get(col, '')] for col in required_columns}

    # Encoding label untuk kolom kategorikal
    for col in label_encoders:
        if col in processed_input:
            val = str(processed_input[col][0])
            if val in label_encoders[col].classes_:
                processed_input[col] = label_encoders[col].transform([val])
            else:
                # Jika input tidak ada di label encoder kelas, kasih -1 (atau bisa handle lain)
                processed_input[col] = [-1]

    # Buat DataFrame
    processed_input = pd.DataFrame(processed_input)

    # Scaling numeric features
    processed_input[numeric_features] = scaler.transform(processed_input[numeric_features])

    return processed_input

# --- UI Streamlit ---
st.title("Analisis Keberadaan Data Pelanggan")
st.markdown("<h3>Masukkan Data Pelanggan</h3>", unsafe_allow_html=True)

# Form input dari user sesuai kolom
age = st.number_input('Umur', min_value=18, max_value=100, value=30)
gender = st.selectbox('Jenis Kelamin', label_encoders['Gender'].classes_)
marital_status = st.selectbox('Status Pernikahan', label_encoders['Marital Status'].classes_)
occupation = st.selectbox('Pekerjaan', label_encoders['Occupation'].classes_)
monthly_income = st.selectbox('Pendapatan Bulanan', label_encoders['Monthly Income'].classes_)
educational_qualifications = st.selectbox('Tingkat Pendidikan', label_encoders['Educational Qualifications'].classes_)
family_size = st.number_input('Jumlah Anggota Keluarga', min_value=1, max_value=20, value=3)
latitude = st.number_input('Latitude', format="%.6f", value=0.0)
longitude = st.number_input('Longitude', format="%.6f", value=0.0)
pin_code = st.number_input('Kode Pos', min_value=100000, max_value=999999, value=123456)

# Gabungkan input ke dictionary
user_input = {
    'Age': age,
    'Gender': gender,
    'Marital Status': marital_status,
    'Occupation': occupation,
    'Monthly Income': monthly_income,
    'Educational Qualifications': educational_qualifications,
    'Family size': family_size,
    'latitude': latitude,
    'longitude': longitude,
    'Pin code': pin_code
}

# Tombol prediksi
if st.button('Telusuri'):
    try:
        processed = preprocess_input(user_input)
        prediction = model.predict(processed)
        st.success(f'Hasil Prediksi: {prediction[0]}')
    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")

# Keterangan hasil prediksi
st.markdown("""
**Keterangan:**

- `0` : Tidak ada data pembeli dengan kriteria tersebut dalam dataset  
- `1` : Terdapat data pembeli dengan kriteria tersebut dalam dataset
""")
