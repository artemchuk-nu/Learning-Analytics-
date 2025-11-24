# Библиотеки для работы с данными и визуализации
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# Предобработка данных
from sklearn.preprocessing import LabelEncoder, StandardScaler
# Разделение данных и поиск гиперпараметров
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
# Классификаторы
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
from sklearn.tree import DecisionTreeClassifier
# Регрессоры
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
# Метрики
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc,
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
# Глубокое обучение
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow import keras
from tensorflow.keras import layers

def average_setting(y):
    n_classes = len(np.unique(y))
    if n_classes == 2:
        return 'binary'
    else:
        return 'macro'

# Загрузка и первичный анализ данных
df = pd.read_csv('student_performance_dataset.csv')
print("═" * 80)
print("Первые 5 строк:")
print("═" * 80)
print(df.head())

# Информация о данных (проверка на пропуски и категориальные данные)
print("═" * 80)
print("\nИнформация о данных:")
print("═" * 80)
print(df.info())

# 1) В каждом столбце 708 заполненных ячеек, это максимальное число, значит, пропусков нет
# 2) Не все данные int или float, есть object, т.е. категориальные, которые нужны кодировать

# Предобработка
# Удалим столбец Student_ID, т.к. этот признак не имеет связей с целевой переменной
df = df.drop('Student_ID', axis=1)
print("═" * 80)
print("\nПосле удаления столбца 'Student_ID':")
print("═" * 80)
print(df.head().to_string())

# Кодируем категориальные данные
# Выведем столбцы с типом object
cat_cols = []
for c in df.columns:
    if df[c].dtype == 'object':
        cat_cols.append(c)
print('Столбцы с категориальным типом данных', cat_cols)

# Определим количество уникальных категориальных значений в каждом столбце
cat_cols = ['Gender', 'Parental_Education_Level', 'Internet_Access_at_Home', 'Extracurricular_Activities', 'Pass_Fail']
for c in cat_cols:
    un = df[c].unique()
    print(len(un))

# Создадим копию датафрейма
clean_df = df.copy()

# Для каждого столбца создадим свой кодировщик
# One-Hot Encoder для столбца с номинальным типом данных: Gender
clean_df = pd.get_dummies(clean_df, columns=['Gender'])

# Label Encoder для столбцов с порядковым типом данных: Parental_Education_Level, Extracurricular_Activities, Internet_Access_at_Home, Pass_Fail
le_dic = {}
cols_LE = ['Parental_Education_Level', 'Internet_Access_at_Home', 'Extracurricular_Activities', 'Pass_Fail']
for col in cols_LE:
    if col in clean_df.columns:
        le = LabelEncoder()
        clean_df[col] = le.fit_transform(clean_df[col])
        le_dic[col] = le
print("═" * 80)
print('\nПосле кодирования:')
print("═" * 80)
clean_df.info()

# Сохраняем данные Final_Exam_Score для последующей интерпретации
original_final_scores = df['Final_Exam_Score'].copy()

# Масштабируем числовые признаки
numeric_columns = clean_df.select_dtypes(include=[np.number]).columns
print("═" * 80)
print("Числовые колонки:")
print("═" * 80)
print(numeric_columns.tolist())
columns_to_scale = ['Study_Hours_per_Week', 'Attendance_Rate', 'Past_Exam_Scores', 'Final_Exam_Score']
existing_numeric_cols = [col for col in numeric_columns if col in clean_df.columns]

# Создаем и сохраняем scaler для Final_Exam_Score
target_scaler = StandardScaler()
final_exam_scaler = StandardScaler()

if existing_numeric_cols:
    scaler = StandardScaler()
    clean_df[existing_numeric_cols] = scaler.fit_transform(clean_df[existing_numeric_cols])
    print(f"Масштабированы колонки: {existing_numeric_cols}")

    # Обучаем отдельный scaler для Final_Exam_Score
    final_exam_scaler.fit(original_final_scores.values.reshape(-1, 1))
else:
    print("Нет числовых колонок для масштабирования")

print("═" * 80)
print("Данные после предобработки:")
print("═" * 80)
print(clean_df.head().to_string())

# Моделирование и подбор параметров (ML)
# 1. Классификация. Целевая переменная - Pass_Fail
# Делим на признаки и целевую переменную, делим на обучающую и тестовую выборки
X = clean_df.drop(columns=['Final_Exam_Score', 'Pass_Fail'])
y = clean_df['Pass_Fail']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)

# Подбор гиперпараметров и обучение моделей
# Логистическая регрессия
param_grid_LR = {
    'C': [0.001, 0.01, 0.1, 1, 10, 100],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear', 'saga']
}
grid_LR = GridSearchCV(LogisticRegression(max_iter=1000),
                       param_grid_LR, cv=5, scoring='accuracy', n_jobs=-1)
grid_LR.fit(X_train, y_train)
best_model_LR = grid_LR.best_estimator_
predictions_LR = best_model_LR.predict(X_test)

print(f"Логистическая регрессия - лучшие параметры: {grid_LR.best_params_}")
print(f"Логистическая регрессия - лучшая точность: {grid_LR.best_score_:.4f}")
print("═" * 80)

# Дерево решений
param_dist_DT = {
    'max_depth': [3, 5, 7, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10, 15],
    'min_samples_leaf': [1, 2, 4, 6],
    'criterion': ['gini', 'entropy'],
    'max_features': [None, 'sqrt', 'log2', 0.5, 0.7, 0.9]
}

random_DT = RandomizedSearchCV(DecisionTreeClassifier(random_state=42),
                               param_dist_DT, n_iter=50, cv=5,
                               scoring='accuracy', random_state=42, n_jobs=-1)
random_DT.fit(X_train, y_train)
best_model_DT = random_DT.best_estimator_
predictions_DT = best_model_DT.predict(X_test)

print(f"Дерево решений - лучшие параметры: {random_DT.best_params_}")
print(f"Дерево решений - лучшая точность: {random_DT.best_score_:.4f}")
print("═" * 80)

# Случайный лес
param_dist_RF = {
    'n_estimators': [50, 100, 200, 300, 400],
    'max_depth': [5, 10, 15, 20, 25, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None, 0.5, 0.7],
    'bootstrap': [True, False]
}

random_RF = RandomizedSearchCV(RandomForestClassifier(random_state=42),
                               param_dist_RF, n_iter=50, cv=5,
                               scoring='accuracy', random_state=42, n_jobs=-1)
random_RF.fit(X_train, y_train)
best_model_RF = random_RF.best_estimator_
predictions_RF = best_model_RF.predict(X_test)

print(f"Случайный лес - лучшие параметры: {random_RF.best_params_}")
print(f"Случайный лес - лучшая точность: {random_RF.best_score_:.4f}")
print("═" * 80)

# Метод опорных векторов
param_grid_SVM = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto', 0.1, 1]
}

grid_SVM = GridSearchCV(svm.SVC(random_state=42, probability=True),
                        param_grid_SVM, cv=5, scoring='accuracy', n_jobs=-1)
grid_SVM.fit(X_train, y_train)
best_model_SVM = grid_SVM.best_estimator_
predictions_SVM = best_model_SVM.predict(X_test)

print(f"SVM - лучшие параметры: {grid_SVM.best_params_}")
print(f"SVM - лучшая точность: {grid_SVM.best_score_:.4f}")
print("═" * 80)

# Оценка моделей
average_setting_value = average_setting(y)
print(f"Определен параметр average: {average_setting_value}")
print(f"Количество классов: {len(np.unique(y))}")
print(f"Уникальные значения: {np.unique(y)}")

metrics_data = {
    'Model': ['Logistic Regression', 'Decision Tree Classifier', 'Random Forest Classifier', 'SVM'],
    'Accuracy': [
        accuracy_score(y_test, predictions_LR),
        accuracy_score(y_test, predictions_DT),
        accuracy_score(y_test, predictions_RF),
        accuracy_score(y_test, predictions_SVM)
    ],
    'Precision': [
        precision_score(y_test, predictions_LR, average=average_setting_value, zero_division=0),
        precision_score(y_test, predictions_DT, average=average_setting_value, zero_division=0),
        precision_score(y_test, predictions_RF, average=average_setting_value, zero_division=0),
        precision_score(y_test, predictions_SVM, average=average_setting_value, zero_division=0)
    ],
    'Recall': [
        recall_score(y_test, predictions_LR, average=average_setting_value, zero_division=0),
        recall_score(y_test, predictions_DT, average=average_setting_value, zero_division=0),
        recall_score(y_test, predictions_RF, average=average_setting_value, zero_division=0),
        recall_score(y_test, predictions_SVM, average=average_setting_value, zero_division=0)
    ],
    'F1-Score': [
        f1_score(y_test, predictions_LR, average=average_setting_value, zero_division=0),
        f1_score(y_test, predictions_DT, average=average_setting_value, zero_division=0),
        f1_score(y_test, predictions_RF, average=average_setting_value, zero_division=0),
        f1_score(y_test, predictions_SVM, average=average_setting_value, zero_division=0)
    ],
    'ROC-AUC': [
        roc_auc_score(y_test, predictions_LR),
        roc_auc_score(y_test, predictions_DT),
        roc_auc_score(y_test, predictions_RF),
        roc_auc_score(y_test, predictions_SVM)
    ]
}

metrics_df = pd.DataFrame(metrics_data)
print("═" * 80)
print("Сводная таблица метрик")
print("═" * 80)
print(metrics_df.round(3))
print()

# Определяем лучшую модель в соответсвии с разными метриками
best_accuracy = metrics_df.loc[metrics_df['Accuracy'].idxmax()]
best_precision = metrics_df.loc[metrics_df['Precision'].idxmax()]
best_recall = metrics_df.loc[metrics_df['Recall'].idxmax()]
best_f1 = metrics_df.loc[metrics_df['F1-Score'].idxmax()]
best_auc = metrics_df.loc[metrics_df['ROC-AUC'].idxmax()]

print("═" * 80)
print("Модели с лучшими показателями по каждой метрике:")
print("═" * 80)
print(f"Accuracy:    {best_accuracy['Model']} ({best_accuracy['Accuracy']:.3f})")
print(f"Precision:   {best_precision['Model']} ({best_precision['Precision']:.3f})")
print(f"Recall:      {best_recall['Model']} ({best_recall['Recall']:.3f})")
print(f"F1-Score:    {best_f1['Model']} ({best_f1['F1-Score']:.3f})")
print(f"ROC-AUC:     {best_auc['Model']} ({best_auc['ROC-AUC']:.3f})")
print()

# Визуализируем результаты
# Построение ROC-кривых на одном графике
y_pred_prob_LR = best_model_LR.predict_proba(X_test)[:, 1]
y_pred_prob_DT = best_model_DT.predict_proba(X_test)[:, 1]
y_pred_prob_RF = best_model_RF.predict_proba(X_test)[:, 1]
y_pred_prob_SVM = best_model_SVM.predict_proba(X_test)[:, 1]

fpr_LR, tpr_LR, _ = roc_curve(y_test, y_pred_prob_LR)
fpr_DT, tpr_DT, _ = roc_curve(y_test, y_pred_prob_DT)
fpr_RF, tpr_RF, _ = roc_curve(y_test, y_pred_prob_RF)
fpr_SVM, tpr_SVM, _ = roc_curve(y_test, y_pred_prob_SVM)

roc_auc_LR = auc(fpr_LR, tpr_LR)
roc_auc_DT = auc(fpr_DT, tpr_DT)
roc_auc_RF = auc(fpr_RF, tpr_RF)
roc_auc_SVM = auc(fpr_SVM, tpr_SVM)

plt.figure(figsize=(10, 8))
plt.plot(fpr_LR, tpr_LR, color='blue', lw=2, label=f'Logistic Regression (AUC = {roc_auc_LR:.3f})')
plt.plot(fpr_DT, tpr_DT, color='yellow', lw=2, label=f'Decision Tree (AUC = {roc_auc_DT:.3f})')
plt.plot(fpr_RF, tpr_RF, color='green', lw=2, label=f'Random Forest (AUC = {roc_auc_RF:.3f})')
plt.plot(fpr_SVM, tpr_SVM, color='red', lw=2, label=f'SVM (AUC = {roc_auc_SVM:.3f})')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривые для всех моделей')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.show()

# 2. Регрессия. Целевая переменная - Final_Exam_Score.
# Делим на признаки и целевую переменную, делим на обучающую и тестовую выборки
X = clean_df.drop(columns=['Pass_Fail', 'Final_Exam_Score'])
y = clean_df['Final_Exam_Score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Сохраняем индексы
train_indices = y_train.index
test_indices = y_test.index

# Восстанавливаем оригинальные значения для тестовой выборки
y_test_original = original_final_scores.loc[test_indices].values

print(X_train.shape, X_test.shape)

# Подбор гиперпараметров и обучение моделей
# Линейная регрессия
param_grid_LR = {
    'fit_intercept': [True, False]
}

grid_LR = GridSearchCV(LinearRegression(),
                       param_grid_LR, cv=5, scoring='r2', n_jobs=-1)
grid_LR.fit(X_train, y_train)
best_model_LR = grid_LR.best_estimator_
predictions_LR_scaled = best_model_LR.predict(X_test)

print(f"Линейная регрессия - лучшие параметры: {grid_LR.best_params_}")
print(f"Линейная регрессия - лучший R²: {grid_LR.best_score_:.4f}")
print("═" * 80)

# Дерево решений
param_dist_DT = {
    'max_depth': [3, 5, 7, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10, 15],
    'min_samples_leaf': [1, 2, 4, 6],
    'max_features': [None, 'sqrt', 'log2', 0.5, 0.7, 0.9],
    'criterion': ['squared_error', 'friedman_mse', 'absolute_error']
}

random_DT = RandomizedSearchCV(DecisionTreeRegressor(random_state=42),
                               param_dist_DT, n_iter=50, cv=5,
                               scoring='r2', random_state=42, n_jobs=-1)
random_DT.fit(X_train, y_train)
best_model_DT = random_DT.best_estimator_
predictions_DT_scaled = best_model_DT.predict(X_test)

print(f"Дерево решений - лучшие параметры: {random_DT.best_params_}")
print(f"Дерево решений - лучший R²: {random_DT.best_score_:.4f}")
print("═" * 80)

# Градиентный бустинг
param_dist_GB = {
    'n_estimators': [50, 100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5, 6],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'subsample': [0.8, 0.9, 1.0],
    'max_features': [None, 'sqrt', 'log2', 0.5, 0.7]
}

random_GB = RandomizedSearchCV(GradientBoostingRegressor(random_state=42),
                               param_dist_GB, n_iter=30, cv=5,
                               scoring='r2', random_state=42, n_jobs=-1)
random_GB.fit(X_train, y_train)
best_model_GB = random_GB.best_estimator_
predictions_GB_scaled = best_model_GB.predict(X_test)

print(f"Градиентный бустинг - лучшие параметры: {random_GB.best_params_}")
print(f"Градиентный бустинг - лучший R²: {random_GB.best_score_:.4f}")
print("═" * 80)

# Преобразовываем предсказания в немасштабированные
predictions_LR_original = final_exam_scaler.inverse_transform(predictions_LR_scaled.reshape(-1, 1)).flatten()
predictions_DT_original = final_exam_scaler.inverse_transform(predictions_DT_scaled.reshape(-1, 1)).flatten()
predictions_GB_original = final_exam_scaler.inverse_transform(predictions_GB_scaled.reshape(-1, 1)).flatten()

print("\nПример преобразования масштаба:")
print(
    f"Предсказание LR. Масштабированное: {predictions_LR_scaled[0]:.3f} Оригинальное: {predictions_LR_original[0]:.3f}")
print(f"Реальное значение (оригинальное): {y_test_original[0]:.3f}")

# Оценка моделей на немасштабированных данных
metrics_data = {
    'Model': ['Linear Regression', 'Decision Tree Regressor', 'Gradient Boosting Regressor'],
    'MAE': [
        mean_absolute_error(y_test_original, predictions_LR_original),
        mean_absolute_error(y_test_original, predictions_DT_original),
        mean_absolute_error(y_test_original, predictions_GB_original)
    ],
    'MSE': [
        mean_squared_error(y_test_original, predictions_LR_original),
        mean_squared_error(y_test_original, predictions_DT_original),
        mean_squared_error(y_test_original, predictions_GB_original)
    ],
    'RMSE': [
        np.sqrt(mean_squared_error(y_test_original, predictions_LR_original)),
        np.sqrt(mean_squared_error(y_test_original, predictions_DT_original)),
        np.sqrt(mean_squared_error(y_test_original, predictions_GB_original))
    ],
    'R2': [
        r2_score(y_test_original, predictions_LR_original),
        r2_score(y_test_original, predictions_DT_original),
        r2_score(y_test_original, predictions_GB_original)
    ],
    'MAPE (%)': [
        mean_absolute_percentage_error(y_test_original, predictions_LR_original) * 100,
        mean_absolute_percentage_error(y_test_original, predictions_DT_original) * 100,
        mean_absolute_percentage_error(y_test_original, predictions_GB_original) * 100
    ]
}

metrics_df = pd.DataFrame(metrics_data)
print("═" * 80)
print("Сводная таблица метрик для регрессии")
print("═" * 80)
print(metrics_df.to_string(index=False))

# Определяем лучшую модель в соответствии с разными метриками
best_mae = metrics_df.loc[metrics_df['MAE'].idxmin()]
best_rmse = metrics_df.loc[metrics_df['RMSE'].idxmin()]
best_r2 = metrics_df.loc[metrics_df['R2'].idxmax()]
best_mape = metrics_df.loc[metrics_df['MAPE (%)'].idxmin()]

print("\nМодели с лучшими показателями по каждой метрике:")
print(f"MAE:    {best_mae['Model']} ({best_mae['MAE']:.3f})")
print(f"RMSE:   {best_rmse['Model']} ({best_rmse['RMSE']:.3f})")
print(f"R2:     {best_r2['Model']} ({best_r2['R2']:.3f})")
print(f"MAPE:  {best_mape['Model']} ({best_mape['MAPE (%)']:.1f}%)")
print()

# Визуализируем результаты
models = [
    ('Linear Regression', predictions_LR_original, 'yellow'),
    ('Decision Tree', predictions_DT_original, 'lightblue'),
    ('Gradient Boosting', predictions_GB_original, 'lightgreen')
]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, pred, color) in zip(axes, models):
    min_val = min(y_test_original.min(), pred.min())
    max_val = max(y_test_original.max(), pred.max())

    ax.scatter(y_test_original, pred, alpha=0.6, color=color, edgecolors='black', linewidth=0.5)
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Идеальный прогноз')
    ax.set_xlabel('Фактические значения (оригинальный масштаб)')
    ax.set_ylabel('Предсказанные значения (оригинальный масштаб)')
    ax.set_title(f'{name}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Вычисляем метрики на оригинальных данных
    mae = mean_absolute_error(y_test_original, pred)
    rmse = np.sqrt(mean_squared_error(y_test_original, pred))
    r2 = r2_score(y_test_original, pred)
    mape_val = mean_absolute_percentage_error(y_test_original, pred)

    # Добавляем метрики
    ax.text(0.05, 0.95,
            f'MAE: {mae:.3f}\nRMSE: {rmse:.3f}\nR²: {r2:.3f}\nMAPE: {mape_val:.1f}%',
            transform=ax.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.show()

# Нейронные сети

print("\n" + "═" * 80)
print("Создание нейронных сетей)")
print("═" * 80)

# 1. Нейронная сеть для классификации

print("\nСоздание нейронной сети для классификации...")

# Подготовка данных для классификации
X_class = clean_df.drop(columns=['Final_Exam_Score', 'Pass_Fail'])
y_class = clean_df['Pass_Fail']

# Преобразуем y_class в бинарный формат (0 и 1)
y_class_binary = (y_class > 0).astype(int)

X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
    X_class, y_class_binary, test_size=0.2, random_state=42
)

print(f"Размеры данных для классификации:")
print(f"X_train: {X_train_class.shape}, X_test: {X_test_class.shape}")
print(f"y_train: {y_train_class.shape}, y_test: {y_test_class.shape}")


# Функция для создания модели классификации
def create_classification_model(hidden_layers=2, units=64, learning_rate=0.001):
    model = keras.Sequential()

    # Входной слой - используем Input слой отдельно
    model.add(layers.Input(shape=(X_train_class.shape[1],)))

    # Первый скрытый слой
    model.add(layers.Dense(units, activation='relu'))
    model.add(layers.Dropout(0.2))

    # Дополнительные скрытые слои
    for _ in range(hidden_layers - 1):
        model.add(layers.Dense(units, activation='relu'))
        model.add(layers.Dropout(0.2))

    # Выходной слой (бинарная классификация)
    model.add(layers.Dense(1, activation='sigmoid'))

    # Компиляция модели
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )

    return model


# Подбор параметров для классификации
best_class_score = 0
best_class_params = {}
best_class_model = None
best_class_history = None

print("Подбор параметров для нейронной сети классификации...")

# Простой перебор параметров (для обучения)
param_combinations = [
    (1, 64, 0.001, 32),
    (2, 64, 0.001, 32),
    (2, 128, 0.001, 16),
    (3, 64, 0.001, 32)
]

for hidden_layers, units, learning_rate, batch_size in param_combinations:
    print(f"Тестирование: слои={hidden_layers}, нейроны={units}, lr={learning_rate}, batch={batch_size}")

    try:
        # Создаем модель
        model = create_classification_model(
            hidden_layers=hidden_layers,
            units=units,
            learning_rate=learning_rate
        )

        # Ранняя остановка для предотвращения переобучения
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=0
        )

        # Обучение модели
        history = model.fit(
            X_train_class, y_train_class,
            epochs=100,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[early_stopping],
            verbose=0
        )

        # Оценка модели
        y_pred_proba = model.predict(X_test_class, verbose=0)
        y_pred_class = (y_pred_proba > 0.5).astype(int).flatten()

        accuracy = accuracy_score(y_test_class, y_pred_class)

        print(f"  Точность: {accuracy:.4f}")

        if accuracy > best_class_score:
            best_class_score = accuracy
            best_class_params = {
                'hidden_layers': hidden_layers,
                'units': units,
                'learning_rate': learning_rate,
                'batch_size': batch_size
            }
            best_class_model = model
            best_class_history = history

    except Exception as e:
        print(f"  Ошибка: {e}")
        continue

print(f"\nЛучшие параметры для классификации: {best_class_params}")
print(f"Лучшая точность: {best_class_score:.4f}")

# Дополнительное обучение лучшей модели
if best_class_model is not None:
    print("\nДополнительное обучение лучшей модели классификации...")

    # Перекомпилируем модель для финального обучения
    best_class_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=best_class_params['learning_rate']),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Финальное обучение с меньшим количеством эпох
    final_class_history = best_class_model.fit(
        X_train_class, y_train_class,
        epochs=50,
        batch_size=best_class_params['batch_size'],
        validation_split=0.2,
        verbose=1
    )

    # Предсказания лучшей модели
    y_pred_proba_nn = best_class_model.predict(X_test_class, verbose=0)
    y_pred_nn = (y_pred_proba_nn > 0.5).astype(int).flatten()

    # Метрики для нейронной сети
    nn_class_metrics = {
        'Accuracy': accuracy_score(y_test_class, y_pred_nn),
        'Precision': precision_score(y_test_class, y_pred_nn, zero_division=0),
        'Recall': recall_score(y_test_class, y_pred_nn, zero_division=0),
        'F1-Score': f1_score(y_test_class, y_pred_nn, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test_class, y_pred_proba_nn)
    }

    print("\nМетрики нейронной сети для классификации:")
    for metric, value in nn_class_metrics.items():
        print(f"  {metric}: {value:.4f}")
else:
    print("Не удалось обучить модель классификации!")
    nn_class_metrics = {
        'Accuracy': 0, 'Precision': 0, 'Recall': 0,
        'F1-Score': 0, 'ROC-AUC': 0
    }


# 2. Нейронная сеть для регрессии

print("\n" + "═" * 80)
print("Создание нейронной сети для регрессии...")

# Подготовка данных для регрессии
X_reg = clean_df.drop(columns=['Pass_Fail', 'Final_Exam_Score'])
y_reg = clean_df['Final_Exam_Score']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# Сохраняем индексы для восстановления оригинальных значений
train_indices_reg = y_train_reg.index
test_indices_reg = y_test_reg.index
y_test_original_reg = original_final_scores.loc[test_indices_reg].values

print(f"Размеры данных для регрессии:")
print(f"X_train: {X_train_reg.shape}, X_test: {X_test_reg.shape}")
print(f"y_train: {y_train_reg.shape}, y_test: {y_test_reg.shape}")


# Функция для создания модели регрессии
def create_regression_model(hidden_layers=2, units=64, learning_rate=0.001):
    model = keras.Sequential()

    # Входной слой - используем Input слой отдельно
    model.add(layers.Input(shape=(X_train_reg.shape[1],)))

    # Первый скрытый слой
    model.add(layers.Dense(units, activation='relu'))
    model.add(layers.Dropout(0.2))

    # Дополнительные скрытые слои
    for _ in range(hidden_layers - 1):
        model.add(layers.Dense(units, activation='relu'))
        model.add(layers.Dropout(0.2))

    # Выходной слой (регрессия)
    model.add(layers.Dense(1, activation='linear'))

    # Компиляция модели
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )

    return model


# Подбор параметров для регрессии
best_reg_score = float('inf')
best_reg_params = {}
best_reg_model = None
best_reg_history = None

print("Подбор параметров для нейронной сети регрессии...")

# Простой перебор параметров (для обучения)
param_combinations_reg = [
    (1, 64, 0.001, 32),
    (2, 64, 0.001, 32),
    (2, 128, 0.001, 16),
    (3, 64, 0.001, 32)
]

for hidden_layers, units, learning_rate, batch_size in param_combinations_reg:
    print(f"Тестирование: слои={hidden_layers}, нейроны={units}, lr={learning_rate}, batch={batch_size}")

    try:
        # Создаем модель
        model = create_regression_model(
            hidden_layers=hidden_layers,
            units=units,
            learning_rate=learning_rate
        )

        # Ранняя остановка
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=0
        )

        # Обучение модели
        history = model.fit(
            X_train_reg, y_train_reg,
            epochs=100,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[early_stopping],
            verbose=0
        )

        # Оценка модели
        y_pred_scaled = model.predict(X_test_reg, verbose=0).flatten()
        y_pred_original = final_exam_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

        rmse = np.sqrt(mean_squared_error(y_test_original_reg, y_pred_original))

        print(f"  RMSE: {rmse:.4f}")

        if rmse < best_reg_score:
            best_reg_score = rmse
            best_reg_params = {
                'hidden_layers': hidden_layers,
                'units': units,
                'learning_rate': learning_rate,
                'batch_size': batch_size
            }
            best_reg_model = model
            best_reg_history = history

    except Exception as e:
        print(f"  Ошибка: {e}")
        continue

print(f"\nЛучшие параметры для регрессии: {best_reg_params}")
print(f"Лучший RMSE: {best_reg_score:.4f}")

# Дополнительное обучение лучшей модели
if best_reg_model is not None:
    print("\nДополнительное обучение лучшей модели регрессии...")

    # Перекомпилируем модель для финального обучения
    best_reg_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=best_reg_params['learning_rate']),
        loss='mse',
        metrics=['mae']
    )

    # Финальное обучение
    final_reg_history = best_reg_model.fit(
        X_train_reg, y_train_reg,
        epochs=50,
        batch_size=best_reg_params['batch_size'],
        validation_split=0.2,
        verbose=1
    )

    # Предсказания лучшей модели
    y_pred_scaled_nn = best_reg_model.predict(X_test_reg, verbose=0).flatten()
    y_pred_original_nn = final_exam_scaler.inverse_transform(y_pred_scaled_nn.reshape(-1, 1)).flatten()

    # Метрики для нейронной сети регрессии
    nn_reg_metrics = {
        'MAE': mean_absolute_error(y_test_original_reg, y_pred_original_nn),
        'MSE': mean_squared_error(y_test_original_reg, y_pred_original_nn),
        'RMSE': np.sqrt(mean_squared_error(y_test_original_reg, y_pred_original_nn)),
        'R2': r2_score(y_test_original_reg, y_pred_original_nn),
        'MAPE (%)': mean_absolute_percentage_error(y_test_original_reg, y_pred_original_nn) * 100
    }

    print("\nМетрики нейронной сети для регрессии:")
    for metric, value in nn_reg_metrics.items():
        print(f"  {metric}: {value:.4f}")
else:
    print("Не удалось обучить модель регрессии!")
    nn_reg_metrics = {
        'MAE': 0, 'MSE': 0, 'RMSE': 0, 'R2': 0, 'MAPE (%)': 0
    }

# Cравнение моделей

print("\n" + "═" * 80)
print("Сравнение моделей ML и DL")
print("═" * 80)

# Сводная таблица для классификации
class_ml_metrics = {
    'Logistic Regression': [0.817, 0.792, 0.859, 0.824, 0.817],
    'Decision Tree': [0.866, 0.851, 0.887, 0.869, 0.866],
    'Random Forest': [0.901, 0.870, 0.944, 0.905, 0.901],
    'SVM': [0.901, 0.880, 0.930, 0.904, 0.901],
    'Neural Network': [
        nn_class_metrics['Accuracy'],
        nn_class_metrics['Precision'],
        nn_class_metrics['Recall'],
        nn_class_metrics['F1-Score'],
        nn_class_metrics['ROC-AUC']
    ]
}

class_metrics_df = pd.DataFrame(class_ml_metrics,
                                index=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']).T

print("\nСводная таблица метрик классификации (ML vs DL):")
print("═" * 80)
print(class_metrics_df.round(3))

# Сводная таблица для регрессии
reg_ml_metrics = {
    'Linear Regression': [3.096, 14.412, 3.796, 0.661, 5.35],
    'Decision Tree': [2.809, 16.950, 4.117, 0.602, 4.83],
    'Gradient Boosting': [1.986, 8.000, 2.828, 0.812, 3.54],
    'Neural Network': [
        nn_reg_metrics['MAE'],
        nn_reg_metrics['MSE'],
        nn_reg_metrics['RMSE'],
        nn_reg_metrics['R2'],
        nn_reg_metrics['MAPE (%)']
    ]
}

reg_metrics_df = pd.DataFrame(reg_ml_metrics,
                              index=['MAE', 'MSE', 'RMSE', 'R2', 'MAPE (%)']).T

print("\nСводная таблица метрик РЕГРЕССИИ (ML vs DL):")
print("═" * 80)
print(reg_metrics_df.round(3))

# Визуализация

# Визуализируем результаты классификации
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Сравниваем по метрике accuracy
models_class = list(class_ml_metrics.keys())
accuracy_scores = [class_ml_metrics[model][0] for model in models_class]

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
bars = axes[0, 0].bar(models_class, accuracy_scores, color=colors)
axes[0, 0].set_title('Сравнение Accuracy\n(Классификация)', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3)

# Добавляем значения на столбцы
for bar, value in zip(bars, accuracy_scores):
    axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# Cравниваем по метрике Recall
recall_scores = [class_ml_metrics[model][2] for model in models_class]

bars = axes[0, 1].bar(models_class, recall_scores, color=colors)
axes[0, 1].set_title('Сравнение Recall\n(Классификация)', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Recall')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].grid(True, alpha=0.3)

for bar, value in zip(bars, recall_scores):
    axes[0, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# Сравниваем по метрике Precision
precision_scores = [class_ml_metrics[model][1] for model in models_class]

bars = axes[1, 0].bar(models_class, precision_scores, color=colors)
axes[1, 0].set_title('Сравнение Precision\n(Классификация)', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('Precision')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].grid(True, alpha=0.3)

for bar, value in zip(bars, precision_scores):
    axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# Heatmap метрик классификации
metrics_to_plot = class_metrics_df[['Accuracy', 'Precision', 'Recall', 'F1-Score']]
sns.heatmap(metrics_to_plot, annot=True, cmap='YlOrRd', fmt='.3f', ax=axes[1, 1],
            cbar_kws={'label': 'Значение метрики'})
axes[1, 1].set_title('Heatmap метрик классификации', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()

# Визуализируем результаты регрессии
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Сравниваем по метрике RMSE
models_reg = list(reg_ml_metrics.keys())
rmse_scores = [reg_ml_metrics[model][2] for model in models_reg]

colors_reg = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd']
bars = axes[0, 0].bar(models_reg, rmse_scores, color=colors_reg)
axes[0, 0].set_title('Сравнение RMSE\n(Регрессия - чем меньше, тем лучше)', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('RMSE')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3)

for bar, value in zip(bars, rmse_scores):
    axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# Сравниваем по метрике R²
r2_scores = [reg_ml_metrics[model][3] for model in models_reg]

bars = axes[0, 1].bar(models_reg, r2_scores, color=colors_reg)
axes[0, 1].set_title('Сравнение R²\n(Регрессия - чем больше, тем лучше)', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('R² Score')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].grid(True, alpha=0.3)

for bar, value in zip(bars, r2_scores):
    axes[0, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# Сравниваем по метрике MAE
mae_scores = [reg_ml_metrics[model][0] for model in models_reg]

bars = axes[1, 0].bar(models_reg, mae_scores, color=colors_reg)
axes[1, 0].set_title('Сравнение MAE\n(Регрессия - чем меньше, тем лучше)', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('MAE')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].grid(True, alpha=0.3)

for bar, value in zip(bars, mae_scores):
    axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# Heatmap метрик регрессии
metrics_to_plot_reg = reg_metrics_df[['MAE', 'RMSE', 'R2', 'MAPE (%)']]
sns.heatmap(metrics_to_plot_reg, annot=True, cmap='YlOrRd_r', fmt='.3f', ax=axes[1, 1],
            cbar_kws={'label': 'Значение метрики'})
axes[1, 1].set_title('Heatmap метрик регрессии', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()


# Определяем лучшие модели и делаем выводы

print("\n" + "═" * 80)
print("Определение лучших моделей ML vs DL")
print("═" * 80)

# Лучшая модель для классификации
best_class_model_name = class_metrics_df['Accuracy'].idxmax()
best_class_accuracy = class_metrics_df.loc[best_class_model_name, 'Accuracy']

print(f"\nЛучшая модель для классификации: {best_class_model_name}")
print(f"   Accuracy: {best_class_accuracy:.3f}")
print(f"   F1-Score: {class_metrics_df.loc[best_class_model_name, 'F1-Score']:.3f}")
print(f"   ROC-AUC: {class_metrics_df.loc[best_class_model_name, 'ROC-AUC']:.3f}")

# Лучшая модель для регрессии
best_reg_model_name = reg_metrics_df['R2'].idxmax()
best_reg_r2 = reg_metrics_df.loc[best_reg_model_name, 'R2']

print(f"\nЛучшая модель для регрессии: {best_reg_model_name}")
print(f"   R²: {best_reg_r2:.3f}")
print(f"   RMSE: {reg_metrics_df.loc[best_reg_model_name, 'RMSE']:.3f}")
print(f"   MAE: {reg_metrics_df.loc[best_reg_model_name, 'MAE']:.3f}")





