import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error

df = pd.read_csv("Task_Files/lab2.2_DS.csv")

X = df[['Temperature (°C)']]
y = df['Ice Cream Sales (units)']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

plt.figure(figsize=(9, 6))
plt.scatter(X_train, y_train, color='blue', label='Обучающая выборка (train)')
plt.scatter(X_test, y_test, color='black', marker='x', s=60, label='Тестовая выборка (test)')

x_grid = pd.DataFrame({
    'Temperature (°C)': np.linspace(X['Temperature (°C)'].min(), X['Temperature (°C)'].max(), 200)
})

results = []

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
y_pred_lin = lin_model.predict(X_test)

results.append({
    'Модель': 'Линейная регрессия (степень 1)',
    'MSE': round(mean_squared_error(y_test, y_pred_lin), 4),
    'R2': round(r2_score(y_test, y_pred_lin), 4),
    'MAPE': round(mean_absolute_percentage_error(y_test, y_pred_lin), 4)
})

plt.plot(x_grid['Temperature (°C)'], lin_model.predict(x_grid),
         color='gray', linestyle='--', linewidth=2, label='Линейная регрессия')

degrees = [2, 3, 4, 6]
colors = {2: 'red', 3: 'green', 4: 'orange', 6: 'purple'}

for d in degrees:
    poly = PolynomialFeatures(degree=d)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    model = LinearRegression()
    model.fit(X_train_poly, y_train)
    y_pred = model.predict(X_test_poly)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    
    results.append({
        'Модель': f'Полином {d}-й степени',
        'MSE': round(mse, 4),
        'R2': round(r2, 4),
        'MAPE': round(mape, 4)
    })
    
    y_grid_pred = model.predict(poly.transform(x_grid))
    plt.plot(x_grid['Temperature (°C)'], y_grid_pred, color=colors[d], linewidth=2, label=f'Полином (степень {d})')

res_df = pd.DataFrame(results)
print("\nТаблица метрик:")
print(res_df.to_string(index=False))

plt.title('Полиномиальная регрессия (разные степени)')
plt.xlabel('Температура (°C)')
plt.ylabel('Продажи мороженого (ед.)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()