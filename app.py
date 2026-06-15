import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Prediksi Harga Ikan",
    page_icon="🐟",
    layout="wide"
)

st.title(
    "🐟 Prediksi Harga Ikan Segar Kabupaten Jember"
)

# ==========================
# LOAD DATA
# ==========================

df = pd.read_excel(
    "harga_ikan.xlsx"
)

df.columns = df.columns.str.strip()

df["tanggal"] = pd.to_datetime(
    df["tanggal"]
)

hasil_model = pd.read_csv(
    "hasil_model.csv"
)

# ==========================
# SIDEBAR
# ==========================

menu = st.sidebar.radio(
    "Menu",
    [
        "Prediksi",
        "Tentang Model"
    ]
)

# ==========================
# HALAMAN MODEL
# ==========================

if menu == "Tentang Model":

    st.header(
        "Informasi Model"
    )

    st.write("""
    Model menggunakan Random Forest Regressor
    dengan feature engineering berupa
    lag 1, lag 2, lag 3, lag 7,
    lag 14 dan lag 30.
    """)

    st.subheader(
        "Hasil Evaluasi"
    )

    st.dataframe(
        hasil_model,
        use_container_width=True
    )

# ==========================
# HALAMAN PREDIKSI
# ==========================

if menu == "Prediksi":

    jenis = st.selectbox(
        "Pilih Jenis Ikan",
        [
            "bandeng",
            "kembung",
            "tuna",
            "tongkol",
            "cakalang"
        ]
    )

    tanggal = st.date_input(
        "Tanggal Prediksi"
    )

    if st.button("Prediksi"):

        model = joblib.load(
            f"model_{jenis}.pkl"
        )

        kolom_ikan = f"ikan_{jenis}"

        tanggal = pd.to_datetime(
            tanggal
        )

        data_histori = df[
            df["tanggal"] < tanggal
        ].sort_values(
            "tanggal"
        )

        if len(data_histori) < 30:

            st.error(
                "Data historis kurang dari 30 hari"
            )

        else:

            lag1 = data_histori.iloc[-1][kolom_ikan]
            lag2 = data_histori.iloc[-2][kolom_ikan]
            lag3 = data_histori.iloc[-3][kolom_ikan]
            lag7 = data_histori.iloc[-7][kolom_ikan]
            lag14 = data_histori.iloc[-14][kolom_ikan]
            lag30 = data_histori.iloc[-30][kolom_ikan]

            data_prediksi = pd.DataFrame({

                "hari":[tanggal.day],
                "bulan":[tanggal.month],
                "tahun":[tanggal.year],

                f"{kolom_ikan}_lag1":[lag1],
                f"{kolom_ikan}_lag2":[lag2],
                f"{kolom_ikan}_lag3":[lag3],
                f"{kolom_ikan}_lag7":[lag7],
                f"{kolom_ikan}_lag14":[lag14],
                f"{kolom_ikan}_lag30":[lag30]

            })

            hasil = model.predict(
                data_prediksi
            )

            st.success(
                f"Prediksi Harga {jenis.capitalize()} = Rp {hasil[0]:,.0f}"
            )

            st.subheader(
                "Grafik Harga Historis"
            )

            st.line_chart(
                data_histori.set_index(
                    "tanggal"
                )[kolom_ikan]
            )

            st.subheader(
                "Data Historis yang Digunakan"
            )

            st.dataframe(
                pd.DataFrame({
                    "Periode":[
                        "H-1",
                        "H-2",
                        "H-3",
                        "H-7",
                        "H-14",
                        "H-30"
                    ],
                    "Harga":[
                        lag1,
                        lag2,
                        lag3,
                        lag7,
                        lag14,
                        lag30
                    ]
                }),
                use_container_width=True
            )