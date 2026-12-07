import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, precision_recall_curve, roc_curve,
    recall_score, precision_score, f1_score, accuracy_score, roc_auc_score
)

# Берем датасет versicolor vs virginica из первой части работы 3.1
# (setosa vs versicolor разделимы на 100%, поэтому для анализа метрик и ошибок берем более сложную пару)
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

df_bin = df[df['target'].isin([1, 2])].copy()
# переводим метки в 0 (versicolor) и 1 (virginica) для удобства расчета метрик
df_bin['target'] = df_bin['target'].map({1: 0, 2: 1})

X = df_bin[iris.feature_names]
y = df_bin['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# --- Часть 1: Метрики и графики для логистической регрессии ---
log_reg = LogisticRegression(random_state=0)
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_test)
y_prob_lr = log_reg.predict_proba(X_test)[:, 1]

print("=== Часть 1: LogisticRegression (versicolor vs virginica) ===")
print(f"Accuracy:  {accuracy_score(y_test, y_pred_lr):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_lr):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_lr):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred_lr):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob_lr):.4f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['versicolor (0)', 'virginica (1)'],
            yticklabels=['versicolor (0)', 'virginica (1)'])
axes[0].set_title('Матрица ошибок (LogReg)')
axes[0].set_xlabel('Предсказанный класс')
axes[0].set_ylabel('Истинный класс')

prec_lr, rec_lr, _ = precision_recall_curve(y_test, y_prob_lr)
axes[1].plot(rec_lr, prec_lr, color='darkorange', linewidth=2, label='LogisticRegression')
axes[1].set_title('PR-кривая (LogReg)')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].grid(True)
axes[1].legend()

fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
axes[2].plot(fpr_lr, tpr_lr, color='blue', linewidth=2, label=f'LogReg (AUC = {roc_auc_score(y_test, y_prob_lr):.2f})')
axes[2].plot([0, 1], [0, 1], color='gray', linestyle='--')
axes[2].set_title('ROC-кривая (LogReg)')
axes[2].set_xlabel('False Positive Rate')
axes[2].set_ylabel('True Positive Rate')
axes[2].grid(True)
axes[2].legend()

plt.tight_layout()
plt.show()

# --- Часть 2: Сравнение LogisticRegression, SVC и KNN ---
models = {
    'LogisticRegression': LogisticRegression(random_state=0),
    'SVC (опорные векторы)': SVC(probability=True, random_state=0),
    'KNN (ближайшие соседи)': KNeighborsClassifier(n_neighbors=5)
}

results = []

fig_cm, axes_cm = plt.subplots(1, 3, figsize=(15, 4.2))
fig_curves, axes_curves = plt.subplots(1, 2, figsize=(12, 5))

colors = ['blue', 'green', 'red']

for idx, (name, model) in enumerate(models.items()):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    results.append({
        'Модель': name,
        'Accuracy': round(acc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1': round(f1, 4),
        'ROC-AUC': round(auc, 4)
    })
    
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes_cm[idx],
                xticklabels=['versicolor', 'virginica'],
                yticklabels=['versicolor', 'virginica'])
    axes_cm[idx].set_title(name)
    axes_cm[idx].set_xlabel('Предсказание')
    axes_cm[idx].set_ylabel('Факт')
    
    p, r, _ = precision_recall_curve(y_test, y_prob)
    axes_curves[0].plot(r, p, color=colors[idx], linewidth=2, label=name)
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes_curves[1].plot(fpr, tpr, color=colors[idx], linewidth=2, label=f'{name} (AUC={auc:.3f})')

fig_cm.suptitle('Сравнение матриц ошибок моделей', y=1.02)
fig_cm.tight_layout()

axes_curves[0].set_title('Сравнение PR-кривых')
axes_curves[0].set_xlabel('Recall')
axes_curves[0].set_ylabel('Precision')
axes_curves[0].grid(True)
axes_curves[0].legend()

axes_curves[1].plot([0, 1], [0, 1], color='gray', linestyle='--')
axes_curves[1].set_title('Сравнение ROC-кривых')
axes_curves[1].set_xlabel('False Positive Rate')
axes_curves[1].set_ylabel('True Positive Rate')
axes_curves[1].grid(True)
axes_curves[1].legend()

fig_curves.tight_layout()
plt.show()

res_df = pd.DataFrame(results)
print("\n=== Часть 2: Сводная таблица метрик ===")
print(res_df.to_string(index=False))