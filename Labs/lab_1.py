import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

filename = input("Введите имя файла (Enter для lab1_DS.csv): ").strip()
if not filename:
    filename = "Task_Files/lab1_DS.csv"

df = pd.read_csv(filename)
cols = list(df.columns)

print("\nСтатистика по столбцам:")
for col in cols:
    print(f"Столбец '{col}':")
    print(f"  Количество (count): {df[col].count()}")
    print(f"  Минимум (min):      {df[col].min()}")
    print(f"  Максимум (max):     {df[col].max()}")
    print(f"  Среднее (mean):     {df[col].mean():.4f}")

if len(cols) > 2:
    print("\nДоступные столбцы:")
    for i, c in enumerate(cols):
        print(f"  {i} - {c}")
    x_idx = int(input("Выберите номер столбца для X: "))
    y_idx = int(input("Выберите номер столбца для Y: "))
    x_col, y_col = cols[x_idx], cols[y_idx]
else:
    print(f"\nСтолбцы: 0 - {cols[0]}, 1 - {cols[1]}")
    ans = input("Поменять местами X и Y? (y/n, по умолчанию n): ").strip().lower()
    if ans == 'y':
        x_col, y_col = cols[1], cols[0]
    else:
        x_col, y_col = cols[0], cols[1]

x = df[x_col].values
y = df[y_col].values

x_mean = np.mean(x)
y_mean = np.mean(y)

b1 = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
b0 = y_mean - b1 * x_mean

print(f"\nПараметры регрессионной прямой:")
print(f"b0 (свободный член) = {b0:.4f}")
print(f"b1 (угловой коэффициент) = {b1:.4f}")
print(f"Уравнение: y = {b0:.2f} + {b1:.2f} * x")

y_pred = b0 + b1 * x

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].scatter(x, y, color='blue', label='Исходные точки')
axes[0].set_title('1. Исходные данные')
axes[0].set_xlabel(x_col)
axes[0].set_ylabel(y_col)
axes[0].grid(True)
axes[0].legend()

axes[1].scatter(x, y, color='blue', label='Исходные точки')
axes[1].plot(x, y_pred, color='red', linewidth=2, label='Прямая МНК')
axes[1].set_title('2. Линейная регрессия')
axes[1].set_xlabel(x_col)
axes[1].set_ylabel(y_col)
axes[1].grid(True)
axes[1].legend()

axes[2].scatter(x, y, color='blue', label='Исходные точки')
axes[2].plot(x, y_pred, color='red', linewidth=2, label='Прямая МНК')

scale = (x.max() - x.min()) / (y.max() - y.min())
for xi, yi, ypi in zip(x, y, y_pred):
    err = abs(yi - ypi)
    w = err * scale
    y_bottom = min(yi, ypi)
    rect = patches.Rectangle(
        (xi, y_bottom), w, err,
        linewidth=1, edgecolor='green', facecolor='lightgreen',
        alpha=0.4, hatch='//'
    )
    axes[2].add_patch(rect)

axes[2].set_title('3. Квадраты ошибок')
axes[2].set_xlabel(x_col)
axes[2].set_ylabel(y_col)
axes[2].grid(True)
axes[2].legend()

plt.tight_layout()
plt.show()