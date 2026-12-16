import json, io, contextlib
from collections import Counter
import pandas as pd
import streamlit as st

@st.cache_resource
def muat_model(path="knn_iris.ipynb"):
    nb = json.load(open(path, encoding="utf-8"))
    ns = {}
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown" and "Integrasi Web" in src:
            break
        if c["cell_type"] != "code":
            continue
        src = "\n".join(l for l in src.splitlines() if "seaborn" not in l)
        if "sb." in src or "plt." in src:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            exec(src, ns)
    return ns

NB = muat_model()
KNN, SCALER = NB["knn"], NB["scaler"]

def prediksi(angka):
    x = SCALER.transform([angka])
    jarak, idx = KNN.kneighbors(x)
    label = NB["y_train"][idx[0]]
    return KNN.predict(x)[0], Counter(label), jarak[0], label


st.set_page_config(page_title="Klasifikasi Iris (KNN)")
st.title("Klasifikasi Bunga Iris")

st.subheader("Masukkan ukuran bunga (cm)")
c1, c2 = st.columns(2)
sepal_len = c1.number_input("Panjang Sepal", min_value=0.1, value=6.7, step=0.1)
sepal_wid = c2.number_input("Lebar Sepal", min_value=0.1, value=3.0, step=0.1)
petal_len = c1.number_input("Panjang Petal", min_value=0.1, value=5.2, step=0.1)
petal_wid = c2.number_input("Lebar Petal", min_value=0.1, value=2.3, step=0.1)

if st.button("Prediksi", type="primary", width="stretch"):
    spesies, votes, jarak, label = prediksi([sepal_len, sepal_wid, petal_len, petal_wid])
    st.success(f"Hasil: **{spesies}**")
    st.write("Suara: " + ", ".join(f"{k} ({v})" for k, v in votes.most_common()))
    st.write(f"{len(label)} tetangga terdekat")
    st.dataframe(
        pd.DataFrame({"Jarak": jarak.round(3), "Spesies": label}, index=range(1, len(label) + 1)),
        width="stretch",
    )

