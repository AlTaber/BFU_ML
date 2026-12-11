import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, roc_curve
)

# 1. Загрузка датасета и разбиение на обучающую и тестовую выборки (70/30)
df = pd.read_csv("Task_Files/diabetes.csv")
X = df.drop(columns=['Outcome'])
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 2. Сравнение LogisticRegression и DecisionTreeClassifier со стандартными настройками
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'DecisionTreeClassifier': DecisionTreeClassifier(random_state=42)
}

comp_rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    comp_rows.append({
        'Модель': name,
        'Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred), 4),
        'Recall': round(recall_score(y_test, y_pred), 4),
        'F1-score': round(f1_score(y_test, y_pred), 4),
        'ROC-AUC': round(roc_auc_score(y_test, y_prob), 4)
    })

comp_df = pd.DataFrame(comp_rows)
print("=== Сравнение моделей со стандартными настройками ===")
print(comp_df.to_string(index=False))

# 3. Исследование зависимости F1-score от глубины дерева (max_depth)
# Выбираем F1-score, так как классы в выборке несбалансированы (500 здоровых и 268 больных),
# а в медицинской диагностике важен баланс между полнотой выявления больных и точностью диагноза.
depths = list(range(1, 16))
train_f1_depth = []
test_f1_depth = []

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    train_f1_depth.append(f1_score(y_train, clf.predict(X_train)))
    test_f1_depth.append(f1_score(y_test, clf.predict(X_test)))

best_depth = depths[int(np.argmax(test_f1_depth))]
print(f"\nОптимальная глубина дерева по F1-score: max_depth = {best_depth} (F1 = {max(test_f1_depth):.4f})")

# Опционально: зависимость F1-score от max_features при оптимальной глубине
features_range = list(range(1, X.shape[1] + 1))
train_f1_feat = []
test_f1_feat = []

for mf in features_range:
    clf = DecisionTreeClassifier(max_depth=best_depth, max_features=mf, random_state=42)
    clf.fit(X_train, y_train)
    train_f1_feat.append(f1_score(y_train, clf.predict(X_train)))
    test_f1_feat.append(f1_score(y_test, clf.predict(X_test)))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(depths, train_f1_depth, 'o-', color='blue', label='Обучающая выборка (Train F1)')
axes[0].plot(depths, test_f1_depth, 'o-', color='green', label='Тестовая выборка (Test F1)')
axes[0].axvline(x=best_depth, color='red', linestyle='--', label=f'Оптимум (depth={best_depth})')
axes[0].set_title('Зависимость F1-score от глубины дерева (max_depth)')
axes[0].set_xlabel('Максимальная глубина (max_depth)')
axes[0].set_ylabel('F1-score')
axes[0].set_xticks(depths)
axes[0].grid(True)
axes[0].legend()

axes[1].plot(features_range, train_f1_feat, 'o-', color='blue', label='Обучающая выборка (Train F1)')
axes[1].plot(features_range, test_f1_feat, 'o-', color='orange', label='Тестовая выборка (Test F1)')
axes[1].set_title(f'Опционально: зависимость F1 от max_features (depth={best_depth})')
axes[1].set_xlabel('Число признаков при разбиении (max_features)')
axes[1].set_ylabel('F1-score')
axes[1].set_xticks(features_range)
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.show()

# 4. Модель с оптимальной глубиной: важность признаков, PR и ROC кривые
best_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
best_tree.fit(X_train, y_train)
y_pred_best = best_tree.predict(X_test)
y_prob_best = best_tree.predict_proba(X_test)[:, 1]

print("\n=== Метрики решающего дерева с оптимальной глубиной ===")
print(f"Accuracy:  {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_best):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_best):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred_best):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob_best):.4f}")

fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5))

# Столбчатая диаграмма важности признаков
importances = pd.Series(best_tree.feature_importances_, index=X.columns).sort_values(ascending=True)
axes2[0].barh(importances.index, importances.values, color='teal')
axes2[0].set_title('Важность признаков (Feature Importances)')
axes2[0].set_xlabel('Важность')
axes2[0].grid(True, axis='x')

# PR-кривая
prec, rec, _ = precision_recall_curve(y_test, y_prob_best)
axes2[1].plot(rec, prec, color='darkorange', linewidth=2, label=f'DecisionTree (depth={best_depth})')
axes2[1].set_title('PR-кривая')
axes2[1].set_xlabel('Recall')
axes2[1].set_ylabel('Precision')
axes2[1].grid(True)
axes2[1].legend()

# ROC-кривая
fpr, tpr, _ = roc_curve(y_test, y_prob_best)
axes2[2].plot(fpr, tpr, color='blue', linewidth=2, label=f'AUC = {roc_auc_score(y_test, y_prob_best):.3f}')
axes2[2].plot([0, 1], [0, 1], color='gray', linestyle='--')
axes2[2].set_title('ROC-кривая')
axes2[2].set_xlabel('False Positive Rate')
axes2[2].set_ylabel('True Positive Rate')
axes2[2].grid(True)
axes2[2].legend()

plt.tight_layout()
plt.show()

# 5. Отрисовка самого дерева решений
plt.figure(figsize=(26, 11))
plot_tree(
    best_tree,
    feature_names=list(X.columns),
    class_names=['No Diabetes (0)', 'Diabetes (1)'],
    filled=True,
    rounded=True,
    fontsize=7
)
plt.title(f'Решающее дерево (max_depth={best_depth})')
plt.tight_layout()
plt.show()