import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials, space_eval

# 1. Загрузка датасета и разбиение на обучающую и тестовую выборки (как в ЛР 5.2)
df = pd.read_csv("Task_Files/diabetes.csv")
X = df.drop(columns=['Outcome'])
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Базовая модель случайного леса с ручными параметрами из работы 5.2 (для сравнения)
rf_manual = RandomForestClassifier(n_estimators=150, max_depth=8, max_features=4, random_state=42)
manual_cv_f1 = cross_val_score(rf_manual, X_train, y_train, cv=5, scoring='f1', n_jobs=-1).mean()
rf_manual.fit(X_train, y_train)
pred_man = rf_manual.predict(X_test)
prob_man = rf_manual.predict_proba(X_test)[:, 1]

# 2. Подбор гиперпараметров с помощью RandomizedSearchCV (Scikit-Learn)
n_estimators_list = [50, 75, 100, 125, 150, 175, 200, 250, 300]
max_depth_list = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, None]
max_features_list = [2, 3, 4, 5, 6, 7, 8]
min_samples_split_list = [2, 4, 6, 8, 10]
min_samples_leaf_list = [1, 2, 3, 4, 5]
criterion_list = ['gini', 'entropy']

param_dist = {
    'n_estimators': n_estimators_list,
    'max_depth': max_depth_list,
    'max_features': max_features_list,
    'min_samples_split': min_samples_split_list,
    'min_samples_leaf': min_samples_leaf_list,
    'criterion': criterion_list
}

n_iter = 50

print("Запуск RandomizedSearchCV...")
t0 = time.perf_counter()
rand_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=n_iter,
    cv=5,
    scoring='f1',
    random_state=42,
    n_jobs=-1
)
rand_search.fit(X_train, y_train)
rand_time = time.perf_counter() - t0

best_rf_rand = rand_search.best_estimator_
pred_rand = best_rf_rand.predict(X_test)
prob_rand = best_rf_rand.predict_proba(X_test)[:, 1]

print(f"RandomizedSearchCV завершен за {rand_time:.2f} сек")
print("Лучшие параметры (Random Search):", rand_search.best_params_)
print(f"Лучший F1 на кросс-валидации: {rand_search.best_score_:.4f}")

# 3. Подбор гиперпараметров с помощью алгоритма TPE и библиотеки Hyperopt
space = {
    'n_estimators': hp.choice('n_estimators', n_estimators_list),
    'max_depth': hp.choice('max_depth', max_depth_list),
    'max_features': hp.choice('max_features', max_features_list),
    'min_samples_split': hp.choice('min_samples_split', min_samples_split_list),
    'min_samples_leaf': hp.choice('min_samples_leaf', min_samples_leaf_list),
    'criterion': hp.choice('criterion', criterion_list)
}

def objective(params):
    clf = RandomForestClassifier(
        n_estimators=int(params['n_estimators']),
        max_depth=None if params['max_depth'] is None else int(params['max_depth']),
        max_features=int(params['max_features']),
        min_samples_split=int(params['min_samples_split']),
        min_samples_leaf=int(params['min_samples_leaf']),
        criterion=params['criterion'],
        random_state=42
    )
    score = cross_val_score(clf, X_train, y_train, cv=5, scoring='f1', n_jobs=-1).mean()
    return {'loss': -score, 'status': STATUS_OK}

trials = Trials()

print("\nЗапуск Hyperopt (TPE)...")
t0 = time.perf_counter()
best_raw = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=n_iter,
    trials=trials,
    rstate=np.random.default_rng(42)
)
tpe_time = time.perf_counter() - t0

best_tpe_params = space_eval(space, best_raw)
best_tpe_cv_f1 = -trials.best_trial['result']['loss']

best_rf_tpe = RandomForestClassifier(
    n_estimators=int(best_tpe_params['n_estimators']),
    max_depth=None if best_tpe_params['max_depth'] is None else int(best_tpe_params['max_depth']),
    max_features=int(best_tpe_params['max_features']),
    min_samples_split=int(best_tpe_params['min_samples_split']),
    min_samples_leaf=int(best_tpe_params['min_samples_leaf']),
    criterion=best_tpe_params['criterion'],
    random_state=42
)
best_rf_tpe.fit(X_train, y_train)
pred_tpe = best_rf_tpe.predict(X_test)
prob_tpe = best_rf_tpe.predict_proba(X_test)[:, 1]

print(f"Hyperopt (TPE) завершен за {tpe_time:.2f} сек")
print("Лучшие параметры (Hyperopt TPE):", best_tpe_params)
print(f"Лучший F1 на кросс-валидации: {best_tpe_cv_f1:.4f}")

# 4. Сравнение найденных гиперпараметров, времени и метрик качества
params_table = pd.DataFrame([
    {
        'Параметр': 'n_estimators',
        'Ручной подбор (5.2)': 150,
        'Random Search': rand_search.best_params_['n_estimators'],
        'Hyperopt (TPE)': best_tpe_params['n_estimators']
    },
    {
        'Параметр': 'max_depth',
        'Ручной подбор (5.2)': 8,
        'Random Search': rand_search.best_params_['max_depth'],
        'Hyperopt (TPE)': best_tpe_params['max_depth']
    },
    {
        'Параметр': 'max_features',
        'Ручной подбор (5.2)': 4,
        'Random Search': rand_search.best_params_['max_features'],
        'Hyperopt (TPE)': best_tpe_params['max_features']
    },
    {
        'Параметр': 'min_samples_split',
        'Ручной подбор (5.2)': 2,
        'Random Search': rand_search.best_params_['min_samples_split'],
        'Hyperopt (TPE)': best_tpe_params['min_samples_split']
    },
    {
        'Параметр': 'min_samples_leaf',
        'Ручной подбор (5.2)': 1,
        'Random Search': rand_search.best_params_['min_samples_leaf'],
        'Hyperopt (TPE)': best_tpe_params['min_samples_leaf']
    },
    {
        'Параметр': 'criterion',
        'Ручной подбор (5.2)': 'gini',
        'Random Search': rand_search.best_params_['criterion'],
        'Hyperopt (TPE)': best_tpe_params['criterion']
    }
])

print("\n=== Сравнение найденных гиперпараметров ===")
print(params_table.to_string(index=False))

results_table = pd.DataFrame([
    {
        'Метод': 'Ручной подбор (ЛР 5.2)',
        'Время (с)': '-',
        'CV F1': round(manual_cv_f1, 4),
        'Test Accuracy': round(accuracy_score(y_test, pred_man), 4),
        'Test Precision': round(precision_score(y_test, pred_man), 4),
        'Test Recall': round(recall_score(y_test, pred_man), 4),
        'Test F1': round(f1_score(y_test, pred_man), 4),
        'Test ROC-AUC': round(roc_auc_score(y_test, prob_man), 4)
    },
    {
        'Метод': 'Random Search (50 итер.)',
        'Время (с)': round(rand_time, 2),
        'CV F1': round(rand_search.best_score_, 4),
        'Test Accuracy': round(accuracy_score(y_test, pred_rand), 4),
        'Test Precision': round(precision_score(y_test, pred_rand), 4),
        'Test Recall': round(recall_score(y_test, pred_rand), 4),
        'Test F1': round(f1_score(y_test, pred_rand), 4),
        'Test ROC-AUC': round(roc_auc_score(y_test, prob_rand), 4)
    },
    {
        'Метод': 'Hyperopt TPE (50 итер.)',
        'Время (с)': round(tpe_time, 2),
        'CV F1': round(best_tpe_cv_f1, 4),
        'Test Accuracy': round(accuracy_score(y_test, pred_tpe), 4),
        'Test Precision': round(precision_score(y_test, pred_tpe), 4),
        'Test Recall': round(recall_score(y_test, pred_tpe), 4),
        'Test F1': round(f1_score(y_test, pred_tpe), 4),
        'Test ROC-AUC': round(roc_auc_score(y_test, prob_tpe), 4)
    }
])

print("\n=== Сравнение времени оптимизации и метрик качества ===")
print(results_table.to_string(index=False))

# 5. Визуализация процесса оптимизации и сравнения времени
rand_scores = rand_search.cv_results_['mean_test_score']
tpe_scores = [-t['result']['loss'] for t in trials.trials]

rand_best_cum = np.maximum.accumulate(rand_scores)
tpe_best_cum = np.maximum.accumulate(tpe_scores)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# График 1: Сходимость F1 по итерациям
iters = np.arange(1, n_iter + 1)
axes[0].plot(iters, rand_best_cum, 'o-', color='blue', markersize=4, label='Random Search (лучший F1)')
axes[0].plot(iters, tpe_best_cum, 's-', color='green', markersize=4, label='Hyperopt TPE (лучший F1)')
axes[0].scatter(iters, rand_scores, color='blue', alpha=0.25, s=20)
axes[0].scatter(iters, tpe_scores, color='green', alpha=0.25, s=20)
axes[0].set_title('Сходимость F1 на кросс-валидации (50 итераций)')
axes[0].set_xlabel('Номер итерации')
axes[0].set_ylabel('CV F1-score')
axes[0].grid(True)
axes[0].legend()

# График 2: Сравнение времени оптимизации
methods = ['Random Search\n(RandomizedSearchCV)', 'Hyperopt\n(TPE)']
times = [rand_time, tpe_time]
bars = axes[1].bar(methods, times, color=['cornflowerblue', 'mediumseagreen'], width=0.45)
axes[1].set_title('Время подбора гиперпараметров (50 итераций)')
axes[1].set_ylabel('Время (сек)')
axes[1].grid(True, axis='y')

for bar, t_val in zip(bars, times):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{t_val:.2f} с", ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()