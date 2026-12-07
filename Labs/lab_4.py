import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Загрузка датасета Boston Housing (локально или напрямую по ссылке без OpenML)
possible_names = ['boston.csv', 'BostonHousing.csv', 'HousingData.csv', 'boston_housing.csv', 'housing.csv']
search_dirs = ['.', '..', 'datasets', os.path.join('..', 'datasets')]

found_file = None
for folder in search_dirs:
    for fname in possible_names:
        full_path = os.path.join(folder, fname)
        if os.path.exists(full_path):
            found_file = full_path
            break
    if found_file:
        break

if found_file:
    print(f"Загружаем локальный файл: {found_file}")
    df = pd.read_csv(found_file)
else:
    print("Локальный CSV не найден, скачиваем датасет по прямой ссылке...")
    try:
        url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
        df = pd.read_csv(url)
    except Exception:
        # резервный вариант с официального сервера StatLib
        statlib_url = "http://lib.stat.cmu.edu/datasets/boston"
        raw_df = pd.read_csv(statlib_url, sep=r"\s+", skiprows=22, header=None)
        data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
        target = raw_df.values[1::2, 2]
        cols = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
        df = pd.DataFrame(data, columns=cols)
        df['MEDV'] = target

# приводим все столбцы к числам и удаляем пропуски (на случай файла HousingData.csv с NA)
df = df.apply(pd.to_numeric, errors='coerce').dropna()
df.columns = [c.upper() for c in df.columns]

X = df.drop(columns=['MEDV'])
y = df['MEDV']

print(f"Размер датасета: {X.shape[0]} строк, {X.shape[1]} признаков")

# масштабируем признаки для корректной работы регуляризации и сравнения весов
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Кривые обучения для 2-х моделей-регрессоров (по метрике R2)
lin_reg = LinearRegression()
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)

train_sizes = np.linspace(0.1, 1.0, 10)

sizes_lr, train_scores_lr, val_scores_lr = learning_curve(
    lin_reg, X_scaled, y, cv=5, scoring='r2', train_sizes=train_sizes, n_jobs=-1
)
sizes_rf, train_scores_rf, val_scores_rf = learning_curve(
    rf_reg, X_scaled, y, cv=5, scoring='r2', train_sizes=train_sizes, n_jobs=-1
)

target_r2 = 0.85  # целевое значение метрики R2

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# График 1: Кривая обучения LinearRegression (R2)
axes[0].plot(sizes_lr, np.mean(train_scores_lr, axis=1), 'o-', color='blue', label='Обучение (Train R2)')
axes[0].plot(sizes_lr, np.mean(val_scores_lr, axis=1), 'o-', color='green', label='Валидация (CV R2)')
axes[0].axhline(y=target_r2, color='red', linestyle='--', linewidth=1.5, label=f'Цель (R2 = {target_r2})')
axes[0].set_title('Кривая обучения: LinearRegression')
axes[0].set_xlabel('Размер обучающей выборки')
axes[0].set_ylabel('R2')
axes[0].set_ylim(0.0, 1.05)
axes[0].grid(True)
axes[0].legend()

# График 2: Кривая обучения RandomForestRegressor (R2)
axes[1].plot(sizes_rf, np.mean(train_scores_rf, axis=1), 'o-', color='blue', label='Обучение (Train R2)')
axes[1].plot(sizes_rf, np.mean(val_scores_rf, axis=1), 'o-', color='green', label='Валидация (CV R2)')
axes[1].axhline(y=target_r2, color='red', linestyle='--', linewidth=1.5, label=f'Цель (R2 = {target_r2})')
axes[1].set_title('Кривая обучения: RandomForest')
axes[1].set_xlabel('Размер обучающей выборки')
axes[1].set_ylabel('R2')
axes[1].set_ylim(0.0, 1.05)
axes[1].grid(True)
axes[1].legend()

# График 3: Кривая обучения относительно ошибки (RMSE) для RandomForest
sizes_err, train_mse_neg, val_mse_neg = learning_curve(
    rf_reg, X_scaled, y, cv=5, scoring='neg_mean_squared_error', train_sizes=train_sizes, n_jobs=-1
)
train_rmse = np.sqrt(-np.mean(train_mse_neg, axis=1))
val_rmse = np.sqrt(-np.mean(val_mse_neg, axis=1))

axes[2].plot(sizes_err, train_rmse, 'o-', color='blue', label='Ошибка обучения (Train RMSE)')
axes[2].plot(sizes_err, val_rmse, 'o-', color='orange', label='Ошибка валидации (CV RMSE)')
axes[2].set_title('Кривая ошибки (RMSE): RandomForest')
axes[2].set_xlabel('Размер обучающей выборки')
axes[2].set_ylabel('RMSE (тыс. $)')
axes[2].grid(True)
axes[2].legend()

plt.tight_layout()
plt.show()

# 3. Разделение на train/test и последовательное обучение линейных моделей
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_tt = StandardScaler()
X_train_sc = scaler_tt.fit_transform(X_train)
X_test_sc = scaler_tt.transform(X_test)

models = {
    'LinearRegression': LinearRegression(),
    'Ridge (alpha=10)': Ridge(alpha=10.0),
    'Lasso (alpha=0.5)': Lasso(alpha=0.5),
    'ElasticNet (opt)': ElasticNet(alpha=0.5, l1_ratio=0.5)
}

metrics_list = []
weights_dict = {'Признак': list(X.columns)}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    metrics_list.append({
        'Модель': name,
        'MSE': round(mse, 4),
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'R2': round(r2, 4)
    })
    
    weights_dict[name] = np.round(model.coef_, 4)

metrics_df = pd.DataFrame(metrics_list)
print("\n=== Сравнение метрик моделей на тестовой выборке ===")
print(metrics_df.to_string(index=False))

weights_df = pd.DataFrame(weights_dict)
print("\n=== Сводная таблица весовых коэффициентов (после стандартизации) ===")
print(weights_df.to_string(index=False))

# 4. Проверка мультиколлинеарности признаков (корреляции |r| > 0.7)
print("\n=== Пары признаков с сильной корреляцией (|r| > 0.7) ===")
corr_matrix = X.corr().abs()
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        r_val = corr_matrix.iloc[i, j]
        if r_val > 0.7:
            print(f"  {corr_matrix.columns[i]} <-> {corr_matrix.columns[j]}: r = {r_val:.3f}")