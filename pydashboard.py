import streamlit as st
import pandas as pd
import plotly.express as px
import google.generativeai as genai

API_KEY = st.secrets["GEMINI_API_KEY"]
genai.configure(api_key=API_KEY)

st.set_page_config(page_title="Dashboard Bisnis AI", layout="wide")
st.title("Dashboard Analitik Bisnis Berbasis AI")
st.caption("Dashboard interaktif untuk analisis performa penjualan dengan insight dari AI")

# load data
df_raw = pd.read_csv(r"E:\Downloads\kagglesuperset\samplesuperset.csv", encoding="latin1")
df_raw["Order Date"] = pd.to_datetime(df_raw["Order Date"])

# filter sidebar
st.sidebar.header("Filter Data")

tgl_min = df_raw["Order Date"].min().date()
tgl_max = df_raw["Order Date"].max().date()
tgl = st.sidebar.date_input("Rentang Tanggal", value=(tgl_min, tgl_max), min_value=tgl_min, max_value=tgl_max)

wilayah = st.sidebar.multiselect("Wilayah", options=sorted(df_raw["Region"].unique()), default=sorted(df_raw["Region"].unique()))
kategori = st.sidebar.multiselect("Kategori", options=sorted(df_raw["Category"].unique()), default=sorted(df_raw["Category"].unique()))
segmen = st.sidebar.multiselect("Segmen", options=sorted(df_raw["Segment"].unique()), default=sorted(df_raw["Segment"].unique()))

if len(tgl) == 2:
    t_awal, t_akhir = pd.Timestamp(tgl[0]), pd.Timestamp(tgl[1])
else:
    t_awal, t_akhir = df_raw["Order Date"].min(), df_raw["Order Date"].max()

df = df_raw[
    (df_raw["Order Date"] >= t_awal) &
    (df_raw["Order Date"] <= t_akhir) &
    (df_raw["Region"].isin(wilayah)) &
    (df_raw["Category"].isin(kategori)) &
    (df_raw["Segment"].isin(segmen))
].copy()

# hitung metrik utama
total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
total_orders = df["Order ID"].nunique()
total_cust = df["Customer ID"].nunique()
avg_order = total_sales / total_orders if total_orders else 0
margin = (total_profit / total_sales * 100) if total_sales else 0
rugi = df[df["Profit"] < 0].shape[0]

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Total Penjualan", f"${total_sales:,.0f}")
col2.metric("Total Keuntungan", f"${total_profit:,.0f}", delta=f"{margin:.1f}% margin")
col3.metric("Total Pesanan", f"{total_orders:,}")
col4.metric("Pelanggan", f"{total_cust:,}")
col5.metric("Rata-rata Nilai Pesanan", f"${avg_order:,.0f}")
col6.metric("Pesanan Merugi", f"{rugi:,}", delta=f"-{rugi/len(df)*100:.1f}%", delta_color="inverse")

st.divider()

# ringkasan data buat AI
by_region = df.groupby("Region")[["Sales","Profit"]].sum().sort_values("Sales", ascending=False)
by_cat = df.groupby("Category")[["Sales","Profit"]].sum().sort_values("Sales", ascending=False)
loss_subcat = df[df["Profit"] < 0].groupby("Sub-Category")["Profit"].sum().sort_values().head(5)
top5_produk = df.groupby("Product Name")["Sales"].sum().sort_values(ascending=False).head(5)

ringkasan = f"""
Total Sales: ${total_sales:,.0f}
Total Profit: ${total_profit:,.0f}
Profit Margin: {margin:.1f}%
Total Orders: {total_orders:,}
Total Customers: {total_cust:,}
Average Order Value: ${avg_order:,.0f}
Loss-making Orders: {rugi:,}

Sales & Profit by Region:
{by_region.to_string()}

Sales & Profit by Category:
{by_cat.to_string()}

Top 5 Loss Sub-Categories:
{loss_subcat.to_string()}

Top 5 Products by Sales:
{top5_produk.to_string()}
"""

# AI insight
st.subheader("Insight Bisnis dari AI")

if st.button("Buat Insight AI"):
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = f"""
Kamu adalah seorang analis bisnis senior.

Analisis data bisnis berikut ini.

Ketentuan:
- Gunakan format markdown
- Gunakan bullet points
- Tulis angka secara polos tanpa bold atau format khusus (contoh: tulis $2,297,201 bukan **$2,297,201**)
- Bold hanya untuk kata label singkat jika perlu, jangan pernah bold angka atau nilai
- Buat analisis yang ringkas
- Maksimal 300 kata

Data:
{ringkasan}

Berikan:
1. Ringkasan Eksekutif
2. Insight Bisnis Utama
3. Potensi Risiko
4. Rekomendasi Bisnis
"""
        resp = model.generate_content(prompt)
        st.success("Insight berhasil dibuat!")
        st.markdown(resp.text)
    except Exception as e:
        st.error(f"Error: {e}")

st.divider()

# chat AI
st.subheader("hasil pertanyaan kamu")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

pertanyaan = st.chat_input("Tulis pertanyaan bisnis kamu...")

if pertanyaan:
    st.session_state.chat_history.append({"role": "user", "content": pertanyaan})
    with st.chat_message("user"):
        st.markdown(pertanyaan)

    with st.chat_message("assistant"):
        try:
            model = genai.GenerativeModel("gemini-2.5-flash")

            hist = []
            for m in st.session_state.chat_history[:-1]:
                r = "user" if m["role"] == "user" else "model"
                hist.append({"role": r, "parts": [m["content"]]})

            chat = model.start_chat(history=hist)
            chat_prompt = f"""
kamu adalah seorang analis bisnis.

data bisnis:
{ringkasan}

pertanyaan:
{pertanyaan}

jawab secara jelas dengan cara professional.
"""
            resp = chat.send_message(chat_prompt)
            st.markdown(resp.text)
            st.session_state.chat_history.append({"role": "assistant", "content": resp.text})
        except Exception as e:
            st.error(f"Error: {e}")

if st.session_state.chat_history:
    if st.button("Hapus Riwayat Chat"):
        st.session_state.chat_history = []
        st.rerun()

st.divider()

# chart-chart
df["Month"] = df["Order Date"].dt.to_period("M").astype(str)
bulanan = df.groupby("Month")[["Sales","Profit"]].sum().reset_index()

fig1 = px.line(bulanan, x="Month", y=["Sales","Profit"], title="Tren Penjualan & Keuntungan per Bulan", markers=True)
st.plotly_chart(fig1, use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    fig2 = px.bar(df.groupby("Region")[["Sales","Profit"]].sum().reset_index(), x="Region", y=["Sales","Profit"], barmode="group", title="Penjualan & Keuntungan per Wilayah")
    st.plotly_chart(fig2, use_container_width=True)

with c2:
    fig3 = px.bar(df.groupby("Category")[["Sales","Profit"]].sum().reset_index(), x="Category", y=["Sales","Profit"], barmode="group", title="Penjualan & Keuntungan per Kategori")
    st.plotly_chart(fig3, use_container_width=True)

top10 = df.groupby("Product Name")["Sales"].sum().sort_values(ascending=False).head(10).reset_index()
fig4 = px.bar(top10, x="Sales", y="Product Name", orientation="h", title="10 Produk Terlaris")
st.plotly_chart(fig4, use_container_width=True)

# deteksi kerugian
st.divider()
st.subheader("Deteksi Kerugian")
st.caption(f"{rugi:,} pesanan merugi terdeteksi ({rugi/len(df)*100:.1f}% dari total)")

c3, c4 = st.columns(2)
with c3:
    ls = df[df["Profit"] < 0].groupby("Sub-Category")["Profit"].sum().sort_values().head(8).reset_index()
    fig5 = px.bar(ls, x="Profit", y="Sub-Category", orientation="h", title="Kerugian Terbesar per Sub-Kategori")
    st.plotly_chart(fig5, use_container_width=True)

with c4:
    lst = df[df["Profit"] < 0].groupby("State")["Profit"].sum().sort_values().head(8).reset_index()
    fig6 = px.bar(lst, x="Profit", y="State", orientation="h", title="Kerugian Terbesar per Negara Bagian")
    st.plotly_chart(fig6, use_container_width=True)

st.divider()

# data mentah
st.subheader("Preview Data Mentah")
tampil_rugi = st.checkbox("Tampilkan pesanan merugi saja")
tampil_df = df[df["Profit"] < 0] if tampil_rugi else df
st.dataframe(tampil_df.head(100))