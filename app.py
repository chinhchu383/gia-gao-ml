import io
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error


# ---------------- CẤU HÌNH GIAO DIỆN ----------------
st.set_page_config(page_title="Dự đoán giá gạo", layout="wide")
st.title("📊 Web dự đoán giá gạo bằng Random Forest")

st.markdown("""
📌 **Chức năng:**
- Upload file Excel
- Tự động xử lý dữ liệu
- Train mô hình Random Forest
- Đánh giá mô hình (MAPE, RMSE, MAE)
- Phân tích độ quan trọng của biến (Gini + Permutation)
""")

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Cấu hình mô hình")

RANDOM_STATE = st.sidebar.number_input("Trạng thái ngẫu nhiên", value=25)
N_ESTIMATORS = st.sidebar.slider("Số cây (ước lượng)", 50, 1000, 200)
MIN_SAMPLES_LEAF = st.sidebar.slider("Mẫu lá tối thiểu", 1, 20, 3)
TEST_RATIO = st.sidebar.slider("Tỷ lệ test", 0.05, 0.5, 0.2)

do_perm = st.sidebar.checkbox("Chạy Tầm quan trọng của hoán vị", value=True)
PERM_N_REPEATS = st.sidebar.slider("Số lần lặp hoán vị", 1, 30, 5)
PERM_N_JOBS = st.sidebar.selectbox("Sử dụng CPU", options=[1, -1])
scoring_options = {
    "MAPE (Sai số % tuyệt đối trung bình)": "neg_mean_absolute_percentage_error",
    "MAE (Sai số tuyệt đối trung bình)": "neg_mean_absolute_error",
    "RMSE (Căn sai số bình phương trung bình)": "neg_root_mean_squared_error",
}

scoring_label = st.sidebar.selectbox(
    "Chỉ số đánh giá (Hoán vị)",
    list(scoring_options.keys()),
    index=0
)

SCORING = scoring_options[scoring_label]

st.sidebar.divider()
st.sidebar.caption("💡 Gợi ý: tăng n_repeats để kết quả ổn định hơn")

# ---------------- HÀM HỖ TRỢ ----------------
def robust_rename_columns(df):
    col_map = {}
    for c in df.columns:
        low = str(c).lower()

        if 'time' in low or 'ngày' in low:
            col_map[c] = 'time'
        elif 'giá' in low and 'xuất' in low:
            col_map[c] = 'gia_xk'
        elif 'tỷ' in low or 'usd' in low:
            col_map[c] = 'ty_gia'
        elif 'mưa' in low:
            col_map[c] = 'luong_mua'
        elif 'nhiệt' in low:
            col_map[c] = 'nhiet_do'
        elif 'lượng' in low:
            col_map[c] = 'luong_xuat'
        elif 'trước' in low:
            col_map[c] = 'gia_truoc'

    return df.rename(columns=col_map)


def clean_numeric(df, cols):
    for col in cols:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(',', '')
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def plot_barh(series, title, xlabel):
    fig, ax = plt.subplots(figsize=(7, 4))
    series.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return fig


# ---------------- UPLOAD ----------------
uploaded = st.file_uploader("📂 Upload file Excel", type=["xlsx"])
if not uploaded:
    st.info("Vui lòng upload file để bắt đầu")
    st.stop()

df = pd.read_excel(uploaded)

st.subheader("📄 Dữ liệu ban đầu")
st.write(df.columns.tolist())
st.dataframe(df.head())

df = robust_rename_columns(df)

num_cols = [c for c in ['gia_xk','ty_gia','luong_xuat','gia_truoc','luong_mua','nhiet_do'] if c in df.columns]

if 'time' in df.columns:
    df['time'] = pd.to_datetime(df['time'], errors='coerce')
else:
    df['time'] = pd.date_range(start='2021-01-01', periods=len(df), freq='M')

df = clean_numeric(df, num_cols)
df = df.dropna()

st.subheader("🧹 Dữ liệu sau xử lý")
st.dataframe(df.head())

# ---------------- TRAIN ----------------
feature_cols = [c for c in ['ty_gia','luong_xuat','gia_truoc','luong_mua','nhiet_do'] if c in df.columns]

df = df.sort_values('time')
n_test = int(len(df) * TEST_RATIO)

X_train = df[feature_cols].iloc[:-n_test]
X_test  = df[feature_cols].iloc[-n_test:]
y_train = df['gia_xk'].iloc[:-n_test]
y_test  = df['gia_xk'].iloc[-n_test:]

if st.button("🚀 Train model"):
    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mape = mean_absolute_percentage_error(y_test, y_pred) * 100
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    st.subheader("📊 Kết quả đánh giá")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAPE (%)", f"{mape:.2f}")
    c2.metric("RMSE", f"{rmse:.2f}")
    c3.metric("MAE", f"{mae:.2f}")

    # Gini
    st.subheader("📈 Gini Importance")
    gini = pd.Series(model.feature_importances_, index=feature_cols)
    st.dataframe(gini)

    fig = plot_barh(gini, "Gini Importance", "Mức độ quan trọng")
    st.pyplot(fig)

    # Permutation
    if do_perm:
        st.subheader("🔁 Permutation Importance")
        result = permutation_importance(
            model, X_test, y_test,
            n_repeats=PERM_N_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=PERM_N_JOBS,
            scoring=SCORING
        )

        perm = pd.Series(result.importances_mean, index=feature_cols)
        st.dataframe(perm)

        fig2 = plot_barh(perm, "Permutation Importance", "Ảnh hưởng tới lỗi")
        st.pyplot(fig2)

    # Download model
    buf = io.BytesIO()
    joblib.dump(model, buf)
    buf.seek(0)

    st.download_button(
        "⬇️ Tải model",
        buf.getvalue(),
        "model.joblib"
    )

    st.success("✅ Hoàn thành!")