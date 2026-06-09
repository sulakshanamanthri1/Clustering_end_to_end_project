import streamlit as st
import matplotlib.pyplot as plt

from src.clustering import (
    load_data,
    preprocess_data,
    load_model
)

st.set_page_config(
    page_title="Penguin Clustering",
    layout="wide"
)

st.title("🐧 Penguin Clustering App")

df = load_data()

st.subheader("Dataset")
st.dataframe(df.head())

X_scaled, df_clean = preprocess_data(df)

model = load_model()

clusters = model.predict(X_scaled)

df_clean["Cluster"] = clusters

st.subheader("Clustered Data")

st.dataframe(df_clean.head())

fig, ax = plt.subplots(figsize=(8,5))

scatter = ax.scatter(
    df_clean["bill_length_mm"],
    df_clean["flipper_length_mm"],
    c=df_clean["Cluster"]
)

ax.set_xlabel("Bill Length")
ax.set_ylabel("Flipper Length")
ax.set_title("Penguin Clusters")

plt.colorbar(scatter)

st.pyplot(fig)

st.subheader("Cluster Statistics")

summary = df_clean.groupby(
    "Cluster"
).mean(numeric_only=True)

st.dataframe(summary)