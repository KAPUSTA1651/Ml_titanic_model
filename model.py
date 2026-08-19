from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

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

X_train, X_test, y_train, y_test = train_test_split( # train_test_split — функция, которая разделяет данные на обучающую и тестовую части.
    X, y, # X — признаки пассажиров, и y — правильные ответы (Survived)
    test_size=0.2, # 20% данных отправляем на тестирование, а 80% — на обучение.
    random_state=42, # Фиксируем случайное разделение. Поэтому при повторном запуске пассажиры попадут в те же группы.
    stratify=y # Говорим: при разделении сохрани примерно такое же соотношение Survived = 0 и Survived = 1 в обеих группах.
)

model = tf.keras.Sequential([ # Создаём нейросеть. Sequential означает, что слои идут последовательно, один за другим.
    tf.keras.layers.Dense(16, activation='relu'), # Первый слой — Dense, то есть обычный полносвязный слой. 16 — количество нейронов в этом слое. relu — функция активации. Она помогает нейросети находить нелинейные зависимости в данных.
    tf.keras.layers.Dense(1, activation='sigmoid') # Последний слой содержит один нейрон. sigmoid превращает результат в число от 0 до 1.
])

model.compile( # Настраиваем, как именно модель будет обучаться.
    optimizer='adam', # Adam — алгоритм, который помогает модели изменять свои веса во время обучения, чтобы постепенно делать меньше ошибок.
    loss='binary_crossentropy', # Это функция ошибки для задачи с двумя вариантами ответа: 0 или 1.
    metrics=['accuracy'] # Говорим TensorFlow дополнительно показывать accuracy — долю правильных предсказаний.
)

history = model.fit( # history сохраняет информацию о процессе обучения — например, как менялись ошибка и точность по эпохам.
    X_train, # Даём модели обучающие признаки пассажиров.
    y_train, # Даём правильные ответы для этих пассажиров.
    epochs=20, # Модель пройдёт по обучающим данным 20 раз.
    validation_split=0.2 # От 20% обучающих данных временно отказываемся для обучения и используем их для проверки во время обучения.
)

loss, accuracy = model.evaluate(X_test, y_test) # Даём модели тестовые данные, которые она не использовала для обучения. Она сравнивает свои ответы с y_test. loss — ошибка модели. accuracy — точность.

# print("Точность:", accuracy)

predictions = model.predict(X_test)

predicted_classes = (predictions >= 0.5).astype(int)

accuracy = accuracy_score(y_test, predicted_classes)

model.save("titanic_model.keras") # Сохроняем модель в файл

model = tf.keras.models.load_model("titanic_model.keras") # Загружаем модель из файла



# print(y_test.iloc[:10].values)

# print("Точность:", accuracy)


# print(predicted_classes[:10])
# print(predictions[:10])
# print(df.isnull().sum()) # Выводим количество пропусков в каждом столбце
# print(data.info()) # Выводим информацию о данных
# print(df.head()) # Выводим первые 5 строк данных
# print(df.dtypes) # Проверяем что все столбцы числовые

# print(X_train.shape) # Проверяем размерность обучающей выборки
# print(X_test.shape) # Проверяем размерность тестовой выборки
# print(y_train.shape) # Проверяем размерность целевой переменной обучающей выборки
# print(y_test.shape) # Проверяем размерность целевой переменной тестовой выборки

# prediction = model.predict(X_test.iloc[[0]])

# print("Вероятность выживания:", prediction[0][0])

# if prediction[0][0] >= 0.5:
#     print("Модель предсказывает: выжил")
# else:
#     print("Модель предсказывает: не выжил")

# print("Настоящий ответ:", y_test.iloc[0])

predictions = model.predict(X_test.iloc[:10])

for i in range(10):
    probability = predictions[i][0]
    
    if probability >= 0.5:
        prediction = 1
    else:
        prediction = 0
    
    actual = y_test.iloc[i]
    
    print(
        f"Пассажир {i + 1}: "
        f"вероятность = {probability:.2f}, "
        f"предсказание = {prediction}, "
        f"настоящий ответ = {actual}"
    )