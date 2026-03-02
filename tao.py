import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import numpy as np
file_path = "data/giá gạo/dữ liệu giá gạo.xlsx"
df = pd.read_excel(file_path)
df.columns = ['time', 'gia_xk', 'ty_gia', 'luong_xuat', 'gia_truoc', 'luong_mua', 'nhiet_do']
for col in ['gia_xk', 'ty_gia', 'luong_xuat', 'gia_truoc', 'luong_mua', 'nhiet_do']:
    df[col] = df[col].astype(str).str.replace(',', '')
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 1. Chuẩn bị dữ liệu mới (Loại bỏ 'gia_truoc')
features_sub = ['ty_gia', 'luong_xuat', 'luong_mua', 'nhiet_do']
X_sub = df[features_sub]
y_sub = df['gia_xk']

# 2. Chia lại tập dữ liệu
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_sub, y_sub, test_size=0.2, random_state=42, shuffle=False)

# 3. Huấn luyện mô hình phụ
model_sub = RandomForestRegressor(n_estimators=100, random_state=42)
model_sub.fit(X_train_s, y_train_s)

# 4. Đánh giá nhanh
y_pred_s = model_sub.predict(X_test_s)
r2_s = r2_score(y_test_s, y_pred_s)
print(f"R2 mới (không có gia_truoc): {r2_s:.4f}")

# 5. Vẽ biểu đồ mức độ quan trọng mới
importances_s = model_sub.feature_importances_
feature_importance_df_s = pd.DataFrame({'Yếu tố': features_sub, 'Mức độ quan trọng': importances_s})
feature_importance_df_s = feature_importance_df_s.sort_values(by='Mức độ quan trọng', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df_s['Yếu tố'], feature_importance_df_s['Mức độ quan trọng'], color='orange')
plt.xlabel('Trọng số quan trọng')
plt.title('Tác động của các yếu tố ngoại cảnh đến Giá Gạo (Mô hình phụ)')
plt.show()