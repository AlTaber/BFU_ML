import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

# 1. Загрузка данных и разбиение на обучающую и тестовую выборки (70/30)
df = pd.read_csv("Task_Files/diabetes.csv")
X = df.drop(columns=['Outcome'])
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 2. Базовая модель случайного леса (RandomForestClassifier)
t0 = time.perf_counter()
rf_base = RandomForestClassifier(random_state=42)
rf_base.fit(X_train, y_train)
rf_base_time = time.perf_counter() - t0

y_pred_rf = rf_base.predict(X_test)
y_prob_rf = rf_base.predict_proba(X_test)[:, 1]

print("=== 1. Базовый RandomForestClassifier (стандартные настройки) ===")
print(f"Время обучения: {rf_base_time:.4f} сек")
print(f"Accuracy:  {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred_rf):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob_rf):.4f}")

# 3. Исследование качества RandomForest от глубины деревьев (max_depth)
depths = list(range(1, 16))
rf_depth_f1_tr = []
rf_depth_f1_te = []
rf_depth_acc_te = []

for d in depths:
    rf = RandomForestClassifier(max_depth=d, random_state=42)
    rf.fit(X_train, y_train)
    rf_depth_f1_tr.append(f1_score(y_train, rf.predict(X_train)))
    rf_depth_f1_te.append(f1_score(y_test, rf.predict(X_test)))
    rf_depth_acc_te.append(accuracy_score(y_test, rf.predict(X_test)))

best_depth = depths[int(np.argmax(rf_depth_f1_te))]
print(f"\nЛучшая глубина для RandomForest: max_depth = {best_depth} (Test F1 = {max(rf_depth_f1_te):.4f})")

# 4. Исследование качества RandomForest от количества признаков (max_features)
features_list = list(range(1, X.shape[1] + 1))
rf_feat_f1_te = []
rf_feat_acc_te = []

for mf in features_list:
    rf = RandomForestClassifier(max_features=mf, random_state=42)
    rf.fit(X_train, y_train)
    rf_feat_f1_te.append(f1_score(y_test, rf.predict(X_test)))
    rf_feat_acc_te.append(accuracy_score(y_test, rf.predict(X_test)))

best_mf = features_list[int(np.argmax(rf_feat_f1_te))]
print(f"Лучшее число признаков для RandomForest: max_features = {best_mf} (Test F1 = {max(rf_feat_f1_te):.4f})")

# 5. Исследование качества и времени обучения RandomForest от числа деревьев (n_estimators)
n_trees_list = [10, 25, 50, 100, 150, 200, 300, 500]
rf_trees_f1_te = []
rf_trees_acc_te = []
rf_trees_time = []

for n in n_trees_list:
    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=n, random_state=42)
    rf.fit(X_train, y_train)
    rf_trees_time.append(time.perf_counter() - t0)
    rf_trees_f1_te.append(f1_score(y_test, rf.predict(X_test)))
    rf_trees_acc_te.append(accuracy_score(y_test, rf.predict(X_test)))

best_n = n_trees_list[int(np.argmax(rf_trees_f1_te))]
print(f"Лучшее число деревьев для RandomForest: n_estimators = {best_n} (Test F1 = {max(rf_trees_f1_te):.4f})")

# Отрисовка всех 3 графиков исследования RandomForest
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# График 1: max_depth
axes[0].plot(depths, rf_depth_f1_tr, 'o--', color='cornflowerblue', label='Train F1')
axes[0].plot(depths, rf_depth_f1_te, 'o-', color='green', label='Test F1')
axes[0].plot(depths, rf_depth_acc_te, 's-', color='purple', label='Test Accuracy')
axes[0].set_title('1. Качество от глубины (max_depth)')
axes[0].set_xlabel('max_depth')
axes[0].set_ylabel('Метрика')
axes[0].grid(True)
axes[0].legend()

# График 2: max_features
axes[1].plot(features_list, rf_feat_f1_te, 'o-', color='green', label='Test F1')
axes[1].plot(features_list, rf_feat_acc_te, 's-', color='purple', label='Test Accuracy')
axes[1].set_title('2. Качество от числа признаков (max_features)')
axes[1].set_xlabel('max_features')
axes[1].set_ylabel('Метрика')
axes[1].set_xticks(features_list)
axes[1].grid(True)
axes[1].legend()

# График 3: n_estimators + время обучения на второй оси Y
l1 = axes[2].plot(n_trees_list, rf_trees_f1_te, 'o-', color='green', label='Test F1')
l2 = axes[2].plot(n_trees_list, rf_trees_acc_te, 's-', color='purple', label='Test Accuracy')
axes[2].set_title('3. Качество и время от числа деревьев')
axes[2].set_xlabel('n_estimators')
axes[2].set_ylabel('Метрика (F1 / Accuracy)')
axes[2].grid(True)

ax_time = axes[2].twinx()
l3 = ax_time.plot(n_trees_list, rf_trees_time, '^--', color='darkorange', label='Время обучения (с)')
ax_time.set_ylabel('Время обучения (сек)', color='darkorange')

lines = l1 + l2 + l3
labels = [l.get_label() for l in lines]
axes[2].legend(lines, labels, loc='center right')

plt.tight_layout()
plt.show()

# 6. Классификация с помощью XGBoost и ручной подбор гиперпараметров
# Проверяем несколько наборов параметров: от дефолтных до регуляризованных неглубоких деревьев
xgb_configs = [
    ("XGBoost (стандартный)", dict(n_estimators=100, max_depth=6, learning_rate=0.3, subsample=1.0, reg_alpha=0.0, reg_lambda=1.0)),
    ("XGBoost (depth=3, lr=0.1)", dict(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=1.0, reg_alpha=0.0, reg_lambda=1.0)),
    ("XGBoost (depth=3, lr=0.05, sub=0.8)", dict(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, reg_alpha=0.1, reg_lambda=1.0)),
    ("XGBoost (depth=2, lr=0.05, L1+L2)", dict(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, reg_alpha=0.5, reg_lambda=2.0)),
    ("XGBoost (depth=4, lr=0.1, dart)", dict(booster='dart', n_estimators=100, max_depth=4, learning_rate=0.1, subsample=0.8, reg_alpha=0.1, reg_lambda=1.5)),
]

# Добавим в таблицу для наглядного сравнения базовый и настроенный RandomForest
rf_tuned = RandomForestClassifier(n_estimators=150, max_depth=8, max_features=4, random_state=42)
t0 = time.perf_counter()
rf_tuned.fit(X_train, y_train)
rf_tuned_time = time.perf_counter() - t0

comparison_rows = [
    {
        'Модель': 'RandomForest (базовый, п.1)',
        'Время (с)': round(rf_base_time, 4),
        'Accuracy': round(accuracy_score(y_test, y_pred_rf), 4),
        'Precision': round(precision_score(y_test, y_pred_rf), 4),
        'Recall': round(recall_score(y_test, y_pred_rf), 4),
        'F1-score': round(f1_score(y_test, y_pred_rf), 4),
        'ROC-AUC': round(roc_auc_score(y_test, y_prob_rf), 4)
    },
    {
        'Модель': 'RandomForest (настроенный)',
        'Время (с)': round(rf_tuned_time, 4),
        'Accuracy': round(accuracy_score(y_test, rf_tuned.predict(X_test)), 4),
        'Precision': round(precision_score(y_test, rf_tuned.predict(X_test)), 4),
        'Recall': round(recall_score(y_test, rf_tuned.predict(X_test)), 4),
        'F1-score': round(f1_score(y_test, rf_tuned.predict(X_test)), 4),
        'ROC-AUC': round(roc_auc_score(y_test, rf_tuned.predict_proba(X_test)[:, 1]), 4)
    }
]

for label, params in xgb_configs:
    t0 = time.perf_counter()
    xgb_clf = XGBClassifier(objective='binary:logistic', random_state=42, **params)
    xgb_clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    
    y_pred = xgb_clf.predict(X_test)
    y_prob = xgb_clf.predict_proba(X_test)[:, 1]
    
    comparison_rows.append({
        'Модель': label,
        'Время (с)': round(train_time, 4),
        'Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred), 4),
        'Recall': round(recall_score(y_test, y_pred), 4),
        'F1-score': round(f1_score(y_test, y_pred), 4),
        'ROC-AUC': round(roc_auc_score(y_test, y_prob), 4)
    })

res_df = pd.DataFrame(comparison_rows)
print("\n=== Сравнение RandomForest и вариантов XGBoost ===")
print(res_df.to_string(index=False))