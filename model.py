from sklearn.model_selection import train_test_split

import pandas as pd # Загружаем библиотеку pandas для работы с данными табличного формата
import tensorflow as tf

data = pd.read_csv('Dataset_titanic/train.csv') # Читаем файл

df = data.drop(columns=["Name", "Ticket", "Cabin"]) # Удаляем ненудные столбцы с помощью метода drop() 
df["Sex"] = df["Sex"].map({"male": 0, "female": 1}) # Преобразуем str значения в числовой формат с помощью метода map()
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0]) # Заполняем пропуски в столбце Embarked наиболле встречающимися значениями. fillna() заполняет пропуски
df['Embarked'] = df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2}) # Преобразуем str значения в числовой формат с помощью метода map()
df['Age'] = df['Age'].fillna(df['Age'].median()) # Заполняем пропуски в столбце Age медианным значением

X = df.drop(columns=['Survived']) # Удаляем столбец 'Survived' из признаков
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_split=0.2
)

loss, accuracy = model.evaluate(X_test, y_test)

# print("Точность:", accuracy)

predictions = model.predict(X_test)

print(predictions[:10])
# print(df.isnull().sum()) # Выводим количество пропусков в каждом столбце
# print(data.info()) # Выводим информацию о данных
# print(df.head()) # Выводим первые 5 строк данных
# print(df.dtypes) # Проверяем что все столбцы числовые

# print(X_train.shape) # Проверяем размерность обучающей выборки
# print(X_test.shape) # Проверяем размерность тестовой выборки
# print(y_train.shape) # Проверяем размерность целевой переменной обучающей выборки
# print(y_test.shape) # Проверяем размерность целевой переменной тестовой выборки