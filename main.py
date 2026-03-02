# === SCRIPT HOÀN CHỈNH: load -> tiền xử lý -> train -> Gini + Permutation importance (safe) ===
# Dán nguyên vào 1 cell Jupyter / Colab hoặc lưu file và chạy python script.py
import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error
import joblib

# -------- CONFIG --------
FILE_PATH = "data/giá gạo/dữ liệu giá gạo.xlsx"  # Cập nhật đường dẫn chính xác
RANDOM_STATE = 25
N_ESTIMATORS = 200
MIN_SAMPLES_LEAF = 3
TEST_RATIO = 0.2      # giữ 20% cuối làm test (time-based)
PERM_N_REPEATS = 5    # mặc định nhanh; tăng lên 10-30 nếu có nhiều thời gian
PERM_N_JOBS = 1       # 1 an toàn, -1 nếu muốn tận dụng CPU mạnh
SCORING = 'neg_mean_absolute_percentage_error'  # để biểu diễn permutation dưới dạng tăng MAPE
OUT_DIR = "/mnt/data"
os.makedirs(OUT_DIR, exist_ok=True)

# -------- 1) Load file --------
if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(f"Không tìm thấy file: {FILE_PATH}\nHãy kiểm tra đường dẫn hoặc upload file lên /mnt/data/")

df = pd.read_excel(FILE_PATH)
print("Raw columns:", df.columns.tolist())

# -------- 2) Map & clean columns (robust) --------
col_map = {}
for c in df.columns:
    low = str(c).lower()
    if 'time' in low or 'thời' in low or 'date' in low or 'thoi' in low or 'ngày' in low:
        col_map[c] = 'time'
    elif ('giá' in low or 'gia' in low) and ('xuất' in low or 'xuat' in low or 'xk' in low):
        col_map[c] = 'gia_xk'
    elif 'tỷ' in low or 'ty' in low or 'usd/vnd' in low or 'usd' in low:
        col_map[c] = 'ty_gia'
    elif 'mưa' in low:
        col_map[c] = 'luong_mua'
    elif 'nhiệt' in low or 'nhiet' in low or 'độ c' in low or 'do c' in low:
        col_map[c] = 'nhiet_do'
    elif 'lượng' in low or 'luong' in low or 'kg' in low:
        # assume export volume
        col_map[c] = 'luong_xuat'
    elif 'tháng trước' in low or 'giá tháng' in low or 'gia tháng' in low or 'trước' in low:
        col_map[c] = 'gia_truoc'

df = df.rename(columns=col_map)
print("Columns after rename:", df.columns.tolist())

# expected numeric columns
num_cols = [c for c in ['gia_xk','ty_gia','luong_xuat','gia_truoc','luong_mua','nhiet_do'] if c in df.columns]
if len(num_cols) == 0:
    raise RuntimeError("Không tìm thấy cột numeric mong đợi sau mapping. Columns hiện tại: " + ", ".join(df.columns))

# Clean numeric columns (remove commas if any, coerce to numeric)
for col in num_cols:
    ser = df[col]
    if ser.dtype == object:
        df[col] = ser.astype(str).str.replace(',', '').str.strip()
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Parse time or create synthetic monthly time if missing
if 'time' in df.columns:
    df['time'] = pd.to_datetime(df['time'], errors='coerce')
else:
    df['time'] = pd.date_range(start='2021-09-30', periods=len(df), freq='M')

# Drop rows with essential missing values
df = df.dropna(subset=['time'] + num_cols).reset_index(drop=True)
print("Data size after cleaning:", df.shape)
print(df.head())

# -------- 3) Features & target --------
feature_cols = [c for c in ['ty_gia','luong_xuat','gia_truoc','luong_mua','nhiet_do'] if c in df.columns]
target_col = 'gia_xk'
if target_col not in df.columns:
    raise RuntimeError("Không tìm thấy cột target 'gia_xk' sau khi mapping. Columns: " + ", ".join(df.columns))

X_all = df[feature_cols].copy()
y_all = df[target_col].copy()
print("Features:", feature_cols, " | samples:", len(df))

# -------- 4) Time-based split (keep last TEST_RATIO as test) --------
df_sorted = df.sort_values('time').reset_index(drop=True)
n_test = max(1, int(len(df_sorted) * TEST_RATIO))
X_train = df_sorted[feature_cols].iloc[:-n_test, :].copy()
X_test  = df_sorted[feature_cols].iloc[-n_test:, :].copy()
y_train = df_sorted[target_col].iloc[:-n_test].copy()
y_test  = df_sorted[target_col].iloc[-n_test:].copy()
print(f"Train/test sizes: {len(X_train)} / {len(X_test)} (time-based)")

# -------- 5) Train RandomForest (if needed) --------
model = RandomForestRegressor(
    n_estimators=N_ESTIMATORS,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    n_jobs=-1,
    random_state=RANDOM_STATE
)
model.fit(X_train, y_train)
print("Model trained. n_estimators:", model.n_estimators)

# -------- 6) Evaluate quickly --------
y_pred = model.predict(X_test)
mape = mean_absolute_percentage_error(y_test, y_pred) * 100
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
print(f"Evaluation on test set -> MAPE: {mape:.2f}% | RMSE: {rmse:.4f} | MAE: {mae:.4f}")

# show some comparisons
comp = pd.DataFrame({'time': df_sorted['time'].iloc[-n_test:].values, 'y_true': y_test.values, 'y_pred': y_pred})
print("\nSome test comparisons:")
print(comp.head())

# -------- 7) Gini importance (fast) --------
gini_imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nGini importances:")
print(gini_imp.to_string())

# save gini plot
png_gini = os.path.join(OUT_DIR, "feature_importance_gia_gao_gini.png")
plt.figure(figsize=(6,3.5))
gini_imp.sort_values().plot(kind='barh')
plt.title('Gini Feature Importance (RandomForest)')
plt.xlabel('Gini importance')
plt.tight_layout()
plt.savefig(png_gini, dpi=200, bbox_inches='tight')
plt.close()
print("Saved Gini PNG:", png_gini)

# -------- 8) Permutation importance (safe, fallback if error) --------
try:
    t0 = time.time()
    perm_res = permutation_importance(
        model, X_test, y_test,
        n_repeats=PERM_N_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=PERM_N_JOBS,
        scoring=SCORING
    )
    elapsed = time.time() - t0
    print(f"\nPermutation importance (n_repeats={PERM_N_REPEATS}) computed in {elapsed:.1f}s")

    perm_means = pd.Series(perm_res.importances_mean, index=feature_cols)
    perm_stds  = pd.Series(perm_res.importances_std, index=feature_cols)
    perm_sorted_idx = perm_means.sort_values(ascending=False).index

    perm_df = pd.DataFrame({
        'feature': perm_sorted_idx,
        'perm_mean': perm_means[perm_sorted_idx].values,
        'perm_std': perm_stds[perm_sorted_idx].values,
        'gini_importance': gini_imp.reindex(perm_sorted_idx).values
    })
    # convert to percent points for MAPE scoring
    if SCORING == 'neg_mean_absolute_percentage_error':
        perm_df['perm_mean_pct'] = perm_df['perm_mean'] * 100
        perm_df['perm_std_pct']  = perm_df['perm_std'] * 100
        display_df = perm_df[['feature','perm_mean_pct','perm_std_pct','gini_importance']].copy()
        display_df.columns = ['feature','perm_mean(%)','perm_std(%)','gini_importance']
    else:
        display_df = perm_df[['feature','perm_mean','perm_std','gini_importance']].copy()
        display_df.columns = ['feature','perm_mean','perm_std','gini_importance']

    # save CSV & PNG
    csv_path = os.path.join(OUT_DIR, "feature_importance_gia_gao.csv")
    display_df.to_csv(csv_path, index=False)
    print("Saved CSV:", csv_path)

    png_perm = os.path.join(OUT_DIR, "feature_importance_gia_gao_permutation.png")
    plt.figure(figsize=(6,3.5))
    if SCORING == 'neg_mean_absolute_percentage_error':
        means = perm_df['perm_mean_pct'].values
        stds  = perm_df['perm_std_pct'].values
        xlabel = 'Increase in MAPE (percentage points)'
    else:
        means = perm_df['perm_mean'].values
        stds  = perm_df['perm_std'].values
        xlabel = 'Increase in error (scoring units)'

    names = perm_df['feature'].tolist()
    y_pos = np.arange(len(names))
    plt.barh(y_pos, means, xerr=stds, align='center')
    plt.yticks(y_pos, names)
    plt.gca().invert_yaxis()
    plt.title('Permutation Importance (mean ± std)')
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(png_perm, dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved Permutation PNG:", png_perm)

except Exception as e:
    print("\nPermutation importance failed with error:", repr(e))
    print("You still have Gini importances and the Gini PNG saved. To run full permutation try increasing PERM_N_JOBS or running on a machine with more CPU/time.")

# -------- 9) Save model for reuse --------
model_path = os.path.join(OUT_DIR, "rf_model_gia_gao.joblib")
joblib.dump(model, model_path)
print("Saved model to:", model_path)

# -------- Done --------
print("\nAll outputs (if created) are in:", OUT_DIR)

# -------- IMPROVEMENTS: Robust error handling --------
# Check if essential columns exist after renaming
missing_cols = [c for c in ['gia_xk', 'ty_gia', 'luong_xuat', 'gia_truoc', 'luong_mua', 'nhiet_do'] if c not in df.columns]
if missing_cols:
    print("\n⚠️ Thiếu các cột quan trọng sau khi mapping:", missing_cols)
    print("Các cột hiện có:", df.columns.tolist())
    raise RuntimeError("Không thể tiếp tục vì thiếu cột dữ liệu cần thiết.")

# Check if time column is valid
if 'time' in df.columns and df['time'].isnull().all():
    print("\n⚠️ Cột 'time' không hợp lệ (toàn bộ giá trị null).")
    print("Hãy kiểm tra dữ liệu đầu vào hoặc cột thời gian.")
    raise RuntimeError("Cột 'time' không hợp lệ.")

# Ensure numeric columns are valid
invalid_numeric = [c for c in num_cols if df[c].isnull().all()]
if invalid_numeric:
    print("\n⚠️ Các cột số sau không có giá trị hợp lệ:", invalid_numeric)
    raise RuntimeError("Không thể tiếp tục vì các cột số không hợp lệ.")

print("\n✅ Dữ liệu đã được kiểm tra và hợp lệ.")
