import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# 1. Загрузка датасета Iris и перевод в DataFrame
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print("Сорта ирисов:", iris.target_names)
print("Первые 5 строк датасета:")
print(df.head())

# 2. Графики зависимостей для всех 3 сортов через Matplotlib
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
colors = ['red', 'green', 'blue']

for target_idx, color in enumerate(colors):
    subset = df[df['target'] == target_idx]
    label_name = iris.target_names[target_idx]
    
    axes[0].scatter(subset['sepal length (cm)'], subset['sepal width (cm)'],
                    color=color, label=label_name, alpha=0.8)
    axes[1].scatter(subset['petal length (cm)'], subset['petal width (cm)'],
                    color=color, label=label_name, alpha=0.8)

axes[0].set_title('Зависимость sepal length - sepal width')
axes[0].set_xlabel('sepal length (cm)')
axes[0].set_ylabel('sepal width (cm)')
axes[0].legend()
axes[0].grid(True)

axes[1].set_title('Зависимость petal length - petal width')
axes[1].set_xlabel('petal length (cm)')
axes[1].set_ylabel('petal width (cm)')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# 3. Pairplot через seaborn
sns.pairplot(df.drop(columns=['target']), hue='species', palette=['red', 'green', 'blue'])
plt.suptitle('Pairplot для датасета Iris', y=1.02)
plt.show()

# 4. Подготовка двух бинарных датасетов
# Первый датасет: setosa (0) и versicolor (1)
df_set_ver = df[df['target'].isin([0, 1])]
X1 = df_set_ver[iris.feature_names]
y1 = df_set_ver['target']

# Второй датасет: versicolor (1) и virginica (2)
df_ver_vir = df[df['target'].isin([1, 2])]
X2 = df_ver_vir[iris.feature_names]
y2 = df_ver_vir['target']

# 5. Разбиение на обучающую и тестовую выборки и обучение LogisticRegression
X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.3, random_state=42, stratify=y1)
clf1 = LogisticRegression(random_state=0)
clf1.fit(X1_train, y1_train)
y1_pred = clf1.predict(X1_test)

print("\n--- Датасет 1: setosa vs versicolor ---")
print("Предсказания:", y1_pred)
print("Реальные:    ", y1_test.values)
print(f"Точность (score): {clf1.score(X1_test, y1_test):.4f}")

X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.3, random_state=42, stratify=y2)
clf2 = LogisticRegression(random_state=0)
clf2.fit(X2_train, y2_train)
y2_pred = clf2.predict(X2_test)

print("\n--- Датасет 2: versicolor vs virginica ---")
print("Предсказания:", y2_pred)
print("Реальные:    ", y2_test.values)
print(f"Точность (score): {clf2.score(X2_test, y2_test):.4f}")

# 6. Генерация случайного датасета через make_classification и классификация
X_gen, y_gen = make_classification(
    n_samples=1000, n_features=2, n_redundant=0,
    n_informative=2, random_state=1, n_clusters_per_class=1
)

plt.figure(figsize=(7, 5))
plt.scatter(X_gen[y_gen == 0, 0], X_gen[y_gen == 0, 1], color='royalblue', label='Класс 0', alpha=0.7)
plt.scatter(X_gen[y_gen == 1, 0], X_gen[y_gen == 1, 1], color='tomato', label='Класс 1', alpha=0.7)
plt.title('Сгенерированный датасет (make_classification)')
plt.xlabel('Признак 1')
plt.ylabel('Признак 2')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

Xg_train, Xg_test, yg_train, yg_test = train_test_split(X_gen, y_gen, test_size=0.3, random_state=42, stratify=y_gen)
clf_gen = LogisticRegression(random_state=0)
clf_gen.fit(Xg_train, yg_train)
yg_pred = clf_gen.predict(Xg_test)

print("\n--- Сгенерированный датасет (make_classification) ---")
print(f"Точность (score): {clf_gen.score(Xg_test, yg_test):.4f}")