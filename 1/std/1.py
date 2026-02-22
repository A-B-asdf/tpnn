import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Загрузка данных
df = pd.read_csv('NFT_Top_Collections.csv', index_col=0)  # первый столбец (Index) используем как индекс
print("Размер данных:", df.shape)
print("\nПервые 5 строк:")
print(df.head())
print("\nИнформация о данных:")
df.info()

# Удаление неинформативных столбцов
df.drop(['Name', 'Website', 'Logo'], axis=1, inplace=True)

# Обработка пропусков в Category (заполним "Unknown")
df['Category'] = df['Category'].fillna('Unknown')

# Проверка пропусков в числовых столбцах (если есть – заполним медианой)
num_cols = ['Volume', 'Volume_USD', 'Market_Cap', 'Market_Cap_USD', 'Sales', 
            'Floor_Price', 'Floor_Price_USD', 'Average_Price', 'Average_Price_USD', 
            'Owners', 'Assets', 'Owner_Asset_Ratio']
for col in num_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

z_scores = np.abs(stats.zscore(df[num_cols]))
df_no_outliers = df[(z_scores < 3).all(axis=1)]
print(f"Удалено строк с выбросами: {df.shape[0] - df_no_outliers.shape[0]}")
df = df_no_outliers

# Матрица корреляции
corr_matrix = df[num_cols].corr().abs()

# Визуализация тепловой карты
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', square=True)
plt.title('Тепловая карта корреляции числовых признаков')
plt.show()

# Выявление пар с высокой корреляцией
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr = [(col, row, upper_tri.loc[row, col]) for row in upper_tri.index for col in upper_tri.columns if upper_tri.loc[row, col] > 0.9]
print("Пары с высокой корреляцией (>0.9):")
for pair in high_corr:
    print(f"{pair[0]} — {pair[1]}: {pair[2]:.2f}")

# Удаление сильно коррелированных признаков
# Будем удалять признаки с суффиксом '_USD', оставляя базовые
to_drop = []
for col1, col2, _ in high_corr:
    if '_USD' in col2 and col2 not in to_drop:
        to_drop.append(col1)
    elif col1 not in to_drop:
        to_drop.append(col1)

# Также удалим Market_Cap, так как целевая переменная будет Market_Cap_USD (они почти идентичны)
#if 'Market_Cap' in num_cols and 'Market_Cap' not in to_drop:
#    to_drop.append('Market_Cap')

# Удалим дубликаты в списке
to_drop = list(set(to_drop))
print("\nУдаляемые признаки:", to_drop)

# Оставляем только полезные признаки
selected_features = [col for col in num_cols if col not in to_drop]
print("Оставшиеся признаки:", selected_features)

# Новый DataFrame с признаками
X = df[selected_features].copy()


# Матрица корреляции
corr_matrix = df[selected_features].corr().abs()

# Визуализация тепловой карты
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', square=True)
plt.title('Тепловая карта корреляции числовых признаков')
plt.show()

# убираем целевую
selected_features = [col for col in num_cols if col != "Market_Cap"]
print("Оставшиеся признаки:", selected_features)


X = df[selected_features].copy()
y = df['Market_Cap'].copy()

# Дискретизация целевой в 4 категории (квартили)
y_binned = pd. (y, q=4, labels=['low', 'medium', 'high', 'very_high'])
print("\nРаспределение целевой после дискретизации:")
print(y_binned.value_counts())

