import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error

df = pd.read_csv("Task_Files/lab2.1_DS.csv")

X = df[['experience']]
y = df['income']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

models = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=10.0),
    'Lasso': Lasso(alpha=100.0),
    'ElasticNet': ElasticNet(alpha=5.0, l1_ratio=0.5)
}

colors = {
    'LinearRegression': 'red',
    'Ridge': 'green',
    'Lasso': 'orange',
    'ElasticNet': 'purple'
}

styles = {
    'LinearRegression': '-',
    'Ridge': '--',
    'Lasso': '-.',
    'ElasticNet': ':'
}

plt.figure(figsize=(9, 6))
plt.scatter(X_train, y_train, color='blue', label='Обучающая выборка (train)')
plt.scatter(X_test, y_test, color='black', marker='x', s=60, label='Тестовая выборка (test)')

x_line = pd.DataFrame({'experience': np.linspace(X['experience'].min(), X['experience'].max(), 100)})

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    print(f"{name}: intercept = {model.intercept_:.2f}, coef = {model.coef_[0]:.2f}")
    
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    
    results.append({
        'Модель': name,
        'b0': round(model.intercept_, 2),
        'b1': round(model.coef_[0], 2),
        'MAE': round(mae, 2),
        'R2': round(r2, 4),
        'MAPE': round(mape, 4)
    })
    
    y_line = model.predict(x_line)
    plt.plot(x_line['experience'], y_line, color=colors[name], linestyle=styles[name], linewidth=2, label=name)

res_df = pd.DataFrame(results)
print("\nТаблица метрик:")
print(res_df.to_string(index=False))

plt.title('Сравнение моделей линейной регрессии')
plt.xlabel('Опыт работы (experience)')
plt.ylabel('Доход (income)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()