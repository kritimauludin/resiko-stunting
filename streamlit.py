import pickle
import streamlit as st
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
from streamlit_option_menu import option_menu
import folium
from streamlit_folium import st_folium
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

# -----------------------------
# Tambahkan CSS untuk sidebar
# -----------------------------
st.markdown("""
    <style>
    .nav-link p { font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Sidebar Menu
# -----------------------------
with st.sidebar:
    selected = option_menu(
        menu_title=None,
        options=["Beranda", "Informasi", "Klasifikasi Resiko Stunting", "Visualisasi Penyebaran & Grafik"],
        icons=["house", "info-circle", "activity", "map"],
        menu_icon="cast",
        default_index=0,
    )

# -----------------------------
# Beranda
# -----------------------------
if selected == "Beranda":
    # Hero Section
    st.markdown("""
    <div style="text-align:center; padding:40px; background:linear-gradient(90deg, #00b4d8, #90e0ef); 
                border-radius:15px; color:white; margin-bottom:25px;">
        <h1 style="font-size:50px;">🌱 Dashboard Aplikasi Resiko Stunting Kabupaten Bogor</h1>
        <p style="font-size:20px;">Pantau, Analisis, dan Cegah Risiko Stunting melalui Data Terpadu</p>
    </div>
    """, unsafe_allow_html=True)

    # Info Highlight
    st.markdown("### 🔍 Fitur Utama")
    col1, col2, col3, col4 = st.columns(4)

    with col3:
        st.markdown("""
        <div style="background-color:#f8f9fa; padding:20px; border-radius:15px; 
                text-align:center; box-shadow:2px 2px 10px #ccc;">
            <h2>📊</h2>
            <h4>Visualisasi Data</h4>
            <p>Grafik interaktif untuk memantau tren stunting per tahun, per kecamatan, dan per kelurahan.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background-color:#f8f9fa; padding:20px; border-radius:15px; 
                text-align:center; box-shadow:2px 2px 10px #ccc;">
            <h2>🧠</h2>
            <h4>Prediksi Risiko</h4>
            <p>Model Deep Learning Bi-LSTM membantu memprediksi keluarga rentan stunting.</p>
        </div>
        """, unsafe_allow_html=True)

    with col1:
        st.markdown("""
        <div style="background-color:#f8f9fa; padding:20px; border-radius:15px; 
                text-align:center; box-shadow:2px 2px 10px #ccc;">
            <h2>ℹ️</h2>
            <h4>Informasi Edukatif</h4>
            <p>Penjelasan pengertian dan faktor risiko stunting serta cara pencegahannya.</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div style="background-color:#f8f9fa; padding:20px; border-radius:15px; 
                text-align:center; box-shadow:2px 2px 10px #ccc;">
            <h2>🗺️</h2>
            <h4>Penyebaran Kasus</h4>
            <p>Pemetaan interaktif untuk melihat distribusi kasus stunting per kelurahan.</p>
        </div>
        """, unsafe_allow_html=True)

    # Call to Action
    st.markdown("""
    <div style="padding:25px; margin-top:20px; background-color:#e6f7ff; border-radius:15px; text-align:center;">
        <h3>🚀 Siap mulai eksplorasi?</h3>
        <p>Pilih menu di sidebar untuk memulai analisis data stunting.</p>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------
# Informasi
# -----------------------------
elif selected == "Informasi":
    st.title("📊 Informasi Resiko Stunting")

    st.markdown("""
    <div style="padding:12px; background-color:#f0f8ff; border-radius:10px; margin-bottom:15px;">
    <h3>👨‍👩‍👧‍👦 Pengertian</h3>
    <p>Keluarga Rentan Stunting (KRS) adalah keluarga yang memiliki satu atau lebih faktor risiko stunting yang terdiri dari keluarga yang memiliki anak remaja puteri/calon pengantin, Ibu Hamil, anak usia 0 – 23 bulan, anak usia 24 – 59 bulan, berasal dari keluarga miskin, pendidikan orang tua rendah, sanitasi lingkungan buruk, dan air minum tidak layak. KRS menjadi indikator sensitif yang belum mencapai target nasional pada tahun 2024. Pemerintah membentuk Tim Percepatan Penurunan stunting (TPPS) yang bertugas dalam pencapaian target laporan akhir tahun.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<h2 style='color:#2c3e50;'>📌 Faktor Risiko Stunting</h2>", unsafe_allow_html=True)

    # Data faktor risiko
    faktor_risiko = [
        ("👶", "Baduta & Balita", "Semakin banyak anak usia <5 tahun, semakin tinggi beban gizi keluarga."),
        ("👩‍👩‍👧", "PUS & PUS Hamil", "Banyak pasangan usia subur dan ibu hamil meningkatkan risiko jika gizi tidak tercukupi."),
        ("🚰", "Sumber Air & Jamban Layak", "Sanitasi buruk meningkatkan penyakit yang mempengaruhi gizi."),
        ("👩", "Usia Ibu (Terlalu Muda/Tua)", "Melahirkan di usia ekstrem berisiko bagi kesehatan ibu & anak."),
        ("👶➕", "Terlalu Dekat/Terlalu Banyak Anak", "Jarak kelahiran pendek & banyak anak membatasi pemenuhan gizi."),
        ("⚠️", "Total PUS 4T", "Banyaknya pasangan usia subur dengan kondisi 4T meningkatkan kerentanan keluarga."),
        ("❌", "Bukan Peserta KB Modern", "Kurangnya akses KB modern membatasi pengaturan kelahiran."),
        ("💸", "Kesejahteraan Prioritas", "Ekonomi rendah berisiko kekurangan gizi pada keluarga.")
    ]

    # Tampilkan dalam grid card
    cols = st.columns(2)
    for i, (icon, title, desc) in enumerate(faktor_risiko):
        with cols[i % 2]:
            st.markdown(f"""
            <div style="background-color:#ffffff; padding:20px; border-radius:15px; 
                        box-shadow:2px 2px 10px #ccc; margin:10px;">
                <h3 style="margin:0;">{icon} {title}</h3>
                <p style="color:#555; margin-top:5px;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    # ===== Bagian Pencegahan =====
    st.markdown("""
    <div style="background-color:#f8f9fa; padding:25px; border-radius:15px; 
                box-shadow:2px 2px 10px #ccc; margin-top:30px;">
        <h2 style="color:#27ae60;">💡 Pencegahan Stunting</h2>
        <p>Beberapa langkah pencegahan yang dapat dilakukan masyarakat:</p>
        <ul>
            <li>🍲 <b>Pemberian ASI Eksklusif</b> selama 6 bulan pertama.</li>
            <li>🥦 <b>MPASI bergizi seimbang</b> setelah 6 bulan.</li>
            <li>💧 <b>Akses air bersih dan sanitasi layak</b> untuk mencegah penyakit infeksi.</li>
            <li>👩‍⚕️ <b>Pemeriksaan rutin ibu hamil</b> dan pemenuhan gizi ibu.</li>
            <li>📚 <b>Edukasi gizi keluarga</b> agar orang tua memahami kebutuhan anak.</li>
            <li>🏥 <b>Imunisasi lengkap</b> untuk mencegah penyakit yang menghambat tumbuh kembang.</li>
            <li>🤝 <b>Dukungan komunitas & pemerintah</b> dalam program pencegahan stunting.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="padding:12px; background-color:#ffe4e1; border-radius:10px; margin-top:15px;">
    <b>✨ Kesimpulan:</b>  
    Resiko stunting dipengaruhi oleh berbagai faktor mulai dari gizi anak, kesehatan ibu, sanitasi, hingga kondisi ekonomi.  
    Pencegahan memerlukan pendekatan holistik: perbaikan gizi, sanitasi, edukasi keluarga, dan program KB.
    </div>
    """, unsafe_allow_html=True)

# -----------------------------
# Klasifikasi Stunting (Bi-LSTM)
# -----------------------------
elif selected == "Klasifikasi Resiko Stunting":
    st.markdown("""
    <div style="text-align:center; padding:20px;">
        <h1 style="color:#2c3e50;">🧠 Prediksi Risiko Stunting</h1>
        <p style="font-size:18px; color:#555;">
            Masukkan faktor-faktor risiko untuk mengetahui apakah keluarga <b>berisiko stunting</b> atau tidak.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Load model & scaler
    try:
        model = tf.keras.models.load_model("model_bilstm.h5", compile=False)
        scaler_mean = np.load("scaler.npy")
        scaler_scale = np.load("scaler_scale.npy")
        scaler = StandardScaler()
        scaler.mean_ = scaler_mean
        scaler.scale_ = scaler_scale
    except Exception as e:
        st.error(f"Gagal memuat model atau scaler: {e}")
        model = None
        scaler = None

    # Helper input
    def binary_input(label):
        return st.selectbox(label, [1, 2], format_func=lambda x: "Ya" if x == 1 else "Tidak")

    st.markdown("### 📋 Input Data Keluarga")

    # Form input dalam card
    with st.container():
        col1, col2 = st.columns(2)

        with col1:
            baduta = binary_input("Apakah Baduta?")
            balita = binary_input("Apakah Balita?")
            pus = binary_input("Apakah PUS?")
            pus_hamil = binary_input("Apakah PUS Hamil?")
            sumber_air_layak_tidak = binary_input("Apakah Sumber Air Tidak Layak?")
            jamban_layak_tidak = binary_input("Apakah Jamban Tidak Layak?")

        with col2:
            terlalu_muda = binary_input("Apakah Terlalu Muda?")
            terlalu_tua = binary_input("Apakah Terlalu Tua?")
            terlalu_dekat = binary_input("Apakah Jarak Kehamilan Terlalu Dekat?")
            terlalu_banyak = binary_input("Apakah Anak Terlalu Banyak?")
            bukan_peserta_kb_modern = binary_input("Apakah Bukan Peserta KB Modern?")
            kesejahteraan_prioritas = st.number_input("Kesejahteraan Prioritas (0–9)", min_value=0, max_value=9, step=1)

    # Tombol Prediksi
    if st.button("🔍 Prediksi Risiko", use_container_width=True):
        if model is None or scaler is None:
            st.error("❌ Model atau scaler tidak tersedia.")
        else:
            features = [
                1 if baduta == 1 else 0,
                1 if balita == 1 else 0,
                1 if pus == 1 else 0,
                1 if pus_hamil == 1 else 0,
                1 if sumber_air_layak_tidak == 1 else 0,
                1 if jamban_layak_tidak == 1 else 0,
                1 if terlalu_muda == 1 else 0,
                1 if terlalu_tua == 1 else 0,
                1 if terlalu_dekat == 1 else 0,
                1 if terlalu_banyak == 1 else 0,
                1 if bukan_peserta_kb_modern == 1 else 0,
                kesejahteraan_prioritas
            ]
            X_input = scaler.transform([features])
            X_input_lstm = X_input.reshape((X_input.shape[0], X_input.shape[1], 1))
            pred_prob = model.predict(X_input_lstm)[0][0]
            pred_class = 1 if pred_prob >= 0.5 else 0

            # Card Hasil Prediksi
            if pred_class == 1:
                st.markdown(f"""
                <div style="background-color:#ffe6e6; padding:25px; border-radius:15px; 
                            text-align:center; box-shadow:2px 2px 10px #ccc; margin-top:20px;">
                    <h2 style="color:#c0392b;">⚠️ Keluarga Berisiko Stunting</h2>
                    <p style="font-size:18px; color:#555;">
                        Probabilitas Risiko: <b>{pred_prob:.2%}</b>
                    </p>
                </div>
                """, unsafe_allow_html=True)
                st.info("💡 Saran Pencegahan: Tingkatkan pola makan bergizi, gunakan layanan kesehatan ibu & anak, serta rencanakan kehamilan dengan baik.")

            else:
                st.markdown(f"""
                <div style="background-color:#e6ffe6; padding:25px; border-radius:15px; 
                            text-align:center; box-shadow:2px 2px 10px #ccc; margin-top:20px;">
                    <h2 style="color:#27ae60;">✅ Tidak Berisiko Stunting</h2>
                    <p style="font-size:18px; color:#555;">
                        Probabilitas Risiko: <b>{pred_prob:.2%}</b>
                    </p>
                </div>
                """, unsafe_allow_html=True)

# -----------------------------
# Visualisasi Penyebaran
# -----------------------------
elif selected == "Visualisasi Penyebaran & Grafik":
    st.title("🌍 Visualisasi Penyebaran Stunting")
    st.markdown("""
    Halaman ini menampilkan **sebaran kasus resiko stunting** di Kabupaten Bogor 
    dengan berbagai bentuk visualisasi:
    - 📍 **Peta Sebaran**: Menunjukkan lokasi beresiko dan tidak beresiko  
    - 📈 **Tren Resiko Stunting**: Perbandingan prevalensi antar tahun  
    - 📊 **Distribusi Desa/Kelurahan**: Jumlah kasus tiap wilayah
    """)
    st.write("---")

    # Fungsi load data
    def load_data(file_path):
        return pd.read_excel(file_path)

    # Spatial visualization
    def spatial_visualization(data):
        data['lat'] = pd.to_numeric(data['Latitude'], errors='coerce')
        data['lon'] = pd.to_numeric(data['Longitude'], errors='coerce')
        data = data.dropna(subset=['lat', 'lon'])
        filtered_data = data[data['risiko_stunting'].isin(['X', 'V'])]

        status_counts = filtered_data.groupby(['lat', 'lon', 'risiko_stunting']).size().unstack(fill_value=0)
        location_info = filtered_data.groupby(['lat', 'lon']).agg({
            'namakelurahan': 'first',
            'namakecamatan': 'first'
        }).reset_index()

        m = folium.Map(location=[filtered_data['lat'].mean(), filtered_data['lon'].mean()], zoom_start=12)

        for (lat, lon), status in status_counts.iterrows():
            count_tidak = int(status.get('X', 0))
            count_ya = int(status.get('V', 0))
            location_row = location_info[(location_info['lat'] == lat) & (location_info['lon'] == lon)]
            kelurahan = location_row['namakelurahan'].values[0]
            kecamatan = location_row['namakecamatan'].values[0]

            # Lingkaran biru = tidak beresiko, merah = beresiko
            if count_tidak > 0:
                folium.Circle(
                    location=(lat, lon),
                    radius=count_tidak * 0.6,
                    color='blue',
                    fill=True,
                    fill_color='blue',
                    fill_opacity=0.4
                ).add_to(m)

            if count_ya > 0:
                folium.Circle(
                    location=(lat, lon),
                    radius=count_ya * 0.6,
                    color='red',
                    fill=True,
                    fill_color='red',
                    fill_opacity=0.4
                ).add_to(m)

            popup_text = f"""
            Kecamatan: {kecamatan},
            Kelurahan: {kelurahan},
            Tidak Beresiko: {count_tidak},
            Beresiko: {count_ya},
            Total: {count_tidak + count_ya}.
            """
            folium.Marker(
                location=(lat, lon),
                popup=folium.Popup(popup_text, max_width=450, parse_html=True),
                icon=folium.Icon(color='green')
            ).add_to(m)

        st_folium(m, width=750, height=500)

    # Line chart
    def line_chart(data):
        if 'tahun' in data.columns and 'namakecamatan' in data.columns:
            data['tahun'] = data['tahun'].astype(int)
            total_per_year = data.groupby('tahun').size().reset_index(name='Total Kasus')
            count_data = data.groupby(['tahun', 'namakecamatan']).size().reset_index(name='Jumlah Kasus')
            count_data = count_data.merge(total_per_year, on='tahun')
            count_data['Persentase Kasus'] = (count_data['Jumlah Kasus'] / count_data['Total Kasus']) * 100

            fig = px.line(
                count_data,
                x='tahun',
                y='Persentase Kasus',
                color='namakecamatan',
                title='📈 Prevalensi Resiko Stunting per Kecamatan',
                markers=True
            )
            fig.update_xaxes(dtick=1, tickformat="d")
            st.plotly_chart(fig, use_container_width=True)

            pivot_table = count_data.pivot(index='tahun', columns='namakecamatan', values='Persentase Kasus').fillna(0)
            pivot_table['Total Kasus'] = total_per_year.set_index('tahun')['Total Kasus'].astype(int)  
            pivot_table.index = pivot_table.index.astype(int)
            pivot_table = pivot_table.T
            pivot_table_display = pivot_table.applymap(lambda x: f"{x:.2f}%" if isinstance(x, float) else f"{x:,}")
            pivot_table_display.loc['Total Kasus'] = pivot_table.loc['Total Kasus'].apply(lambda x: f"{int(x):,}")
            st.dataframe(pivot_table_display)
            
    # Bar chart
    def bar_chart(data):
        if 'tahun' in data.columns and 'namakelurahan' in data.columns and 'risiko_stunting' in data.columns:
            tahun_options = sorted(data['tahun'].unique())
            selected_tahun = st.selectbox("📅 Pilih Tahun:", tahun_options, index=len(tahun_options)-1)
            data = data[data['tahun'] == selected_tahun]

            kategori_options = ['X', 'V']
            selected_kategori = st.multiselect("📌 Pilih Kategori :", kategori_options, default=kategori_options)
            filtered_data = data[data['risiko_stunting'].isin(selected_kategori)]

            if filtered_data.empty:
                st.warning("⚠️ Tidak ada data untuk filter ini.")
                return

            count_data = filtered_data.groupby(['namakelurahan', 'risiko_stunting']).size().reset_index(name='Jumlah Kasus')
            color_map = {'V': 'red', 'X': 'blue'}

            fig = px.bar(
                count_data,
                x='namakelurahan',
                y='Jumlah Kasus',
                color='risiko_stunting',
                title=f'📊 Kasus Resiko Stunting per Desa/Kelurahan ({selected_tahun})',
                labels={'namakelurahan': 'Desa/Kelurahan', 'Jumlah Kasus': 'Jumlah Kasus', 'risiko_stunting': 'Kategori'},
                color_discrete_map=color_map,
                text_auto=True
            )
            fig.update_xaxes(categoryorder="total descending", tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

    # Upload file
    uploaded_file = st.file_uploader("📂 Upload file data resiko stunting", type=['xlsx'])

    if uploaded_file is not None:
        data = load_data(uploaded_file)
        st.success("✅ Data berhasil diunggah!")

        with st.expander("📍 Peta Sebaran", expanded=True):
            st.info("Lingkaran merah = Beresiko, biru = Tidak Beresiko.")
            spatial_visualization(data)

        with st.expander("📈 Tren Resiko Stunting", expanded=False):
            st.info("Menunjukkan persentase stunting tiap tahun di setiap kecamatan.")
            line_chart(data)

        with st.expander("📊 Distribusi Desa/Kelurahan", expanded=False):
            st.info("Jumlah kasus resiko stunting per desa/kelurahan berdasarkan kategori.")
            bar_chart(data)
    else:
        st.info("📌 Silakan upload file data terlebih dahulu.")
