from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Spotify Music Analysis Dashboard",
    layout="wide",
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "SpotifyFeatures.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner="Đang phân cụm dữ liệu...")
def fit_clusters(features: pd.DataFrame, n_clusters: int) -> np.ndarray:
    scaled_features = StandardScaler().fit_transform(features)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    return model.fit_predict(scaled_features)


@st.cache_data(show_spinner="Đang huấn luyện và đánh giá mô hình...")
def evaluate_classifier(
    features: pd.DataFrame, target: pd.Series, groups: pd.Series
) -> tuple[float, float, float, float, np.ndarray, pd.Series]:
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_indices, test_indices = next(
        splitter.split(features, target, groups=groups)
    )
    X_train = features.iloc[train_indices]
    X_test = features.iloc[test_indices]
    y_train = target.iloc[train_indices]
    y_test = target.iloc[test_indices]

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
        ),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    coefficients = pd.Series(
        model.named_steps["logisticregression"].coef_[0],
        index=features.columns,
    )
    return (
        accuracy_score(y_test, predictions),
        precision_score(y_test, predictions, zero_division=0),
        recall_score(y_test, predictions, zero_division=0),
        f1_score(y_test, predictions, zero_division=0),
        confusion_matrix(y_test, predictions, labels=[0, 1]),
        coefficients,
    )


df = load_data()

st.sidebar.title("Spotify Data Analysis")
section = st.sidebar.radio(
    "Chọn nội dung phân tích",
    [
        "Tổng quan dữ liệu",
        "Phân tích đặc trưng âm thanh",
        "Bức tranh thể loại âm nhạc",
        "Phân cụm âm nhạc",
        "Dự đoán mức độ phổ biến",
    ],
)

if section == "Tổng quan dữ liệu":
    st.title("Tổng quan bộ dữ liệu Spotify")
    st.markdown("""
    Dashboard này minh họa quá trình **phân tích dữ liệu âm nhạc Spotify**
    từ khám phá dữ liệu đến mô hình phân tích nâng cao.
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Số bài hát", f"{df.shape[0]:,}")
    col2.metric("Số thuộc tính", df.shape[1])
    col3.metric("Số thể loại", df["genre"].nunique())

    st.subheader("Mẫu dữ liệu")
    st.dataframe(df.head())

elif section == "Phân tích đặc trưng âm thanh":
    st.title("🎚 Phân tích đặc trưng âm thanh")
    features = [
        "danceability",
        "energy",
        "valence",
        "acousticness",
        "instrumentalness",
        "loudness",
        "tempo",
    ]
    feature = st.selectbox("Chọn thuộc tính", features)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df[feature], bins=40)
    ax.set_title(f"Phân phối {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Số lượng bài hát")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("""
    Biểu đồ cho thấy cách các bài hát phân bố theo từng đặc trưng âm thanh,
    từ đó phản ánh **xu hướng âm nhạc phổ biến hiện nay**.
    """)

elif section == "Bức tranh thể loại âm nhạc":
    st.title("🎼 Bức tranh thể loại âm nhạc trên Spotify")
    top_genres = df["genre"].value_counts().head(10)

    fig, ax = plt.subplots(figsize=(8, 4))
    top_genres.plot(kind="bar", ax=ax)
    ax.set_title("Top 10 thể loại phổ biến nhất")
    ax.set_ylabel("Số bài hát")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("""
    Các thể loại như **Pop, Rock, Hip-Hop** chiếm ưu thế rõ rệt,
    phản ánh cấu trúc thị trường âm nhạc trên nền tảng Spotify.
    """)

elif section == "Phân cụm âm nhạc":
    st.title("Phân cụm các nhóm âm nhạc tự nhiên")
    features_cluster = [
        "danceability",
        "energy",
        "valence",
        "acousticness",
        "instrumentalness",
        "loudness",
    ]
    k = st.slider("Chọn số cụm (K)", 2, 8, 5)
    clusters = fit_clusters(df[features_cluster], k)

    cluster_data = df[features_cluster].copy()
    cluster_data["cluster"] = clusters
    cluster_profile = (
        cluster_data.groupby("cluster")[features_cluster].mean().round(3)
    )

    plot_data = cluster_data.sample(
        n=min(10_000, len(cluster_data)),
        random_state=42,
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        plot_data["energy"],
        plot_data["danceability"],
        c=plot_data["cluster"],
        cmap="tab10",
        s=8,
        alpha=0.5,
    )
    ax.set_xlabel("Energy")
    ax.set_ylabel("Danceability")
    ax.set_title("Phân cụm bài hát (Energy vs Danceability)")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Giá trị trung bình các đặc trưng theo cụm")
    st.dataframe(cluster_profile)
    st.markdown("""
    Các cụm phản ánh **những kiểu âm thanh phổ biến**
    (sôi động – thư giãn – không lời),
    dù ranh giới giữa các nhóm không hoàn toàn tách biệt.
    """)

elif section == "Dự đoán mức độ phổ biến":
    st.title("📈 Dự đoán mức độ phổ biến của bài hát")
    threshold = 60
    features_cls = [
        "danceability",
        "energy",
        "valence",
        "loudness",
        "acousticness",
        "instrumentalness",
    ]
    target = (df["popularity"] >= threshold).astype(int)
    accuracy, precision, recall, f1, matrix, coefficients = evaluate_classifier(
        df[features_cls],
        target,
        df["track_id"],
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy (tập kiểm tra)", f"{accuracy:.3f}")
    col2.metric("Precision", f"{precision:.3f}")
    col3.metric("Recall", f"{recall:.3f}")
    col4.metric("F1-score", f"{f1:.3f}")
    st.caption(
        "Nhãn phổ biến được định nghĩa là popularity ≥ 60. "
        "Đánh giá dùng một fold của StratifiedGroupKFold (4 folds), "
        "gom nhóm theo track_id để tránh cùng bài hát xuất hiện ở cả train và test. "
        "class_weight='balanced' giúp xử lý chênh lệch số lượng hai nhãn."
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Không phổ biến", "Phổ biến"], rotation=15)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Không phổ biến", "Phổ biến"])
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title("Confusion Matrix")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    coefficients.sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Ảnh hưởng của các thuộc tính đến độ phổ biến")
    ax.set_xlabel("Hệ số")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("""
    Các thuộc tính như **Loudness, Energy, Danceability**
    có ảnh hưởng tích cực đến khả năng trở nên phổ biến,
    trong khi **Instrumentalness** làm giảm xác suất trở thành hit.
    """)
