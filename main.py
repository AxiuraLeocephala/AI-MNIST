from datetime import datetime

import tensorflow as tf
from keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

def plot_image_predictions(images, labels, predictions, num_images=10):
    plt.figure(figsize=(10, 10))
    for i in range(num_images):
        plt.subplot(5, 2, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(images[i].reshape(28, 28), cmap=plt.cm.binary)
        plt.xlabel(f"True: {labels[i]}, Pred: {np.argmax(predictions[i])}")
        plt.show()

# Загрузка и предобработка данных
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
print(f"1 рубеж пройден в {datetime.now()}")

train_images = train_images / 255.0
test_images = test_images / 255.0
print(f"2 рубеж пройден в {datetime.now()}")

train_images = train_images.reshape((60000, 28 * 28))
test_images = test_images.reshape((10000, 28 * 28))
print(f"3 рубеж пройден в {datetime.now()}")

# Создание модели
model = models.Sequential()
model.add(layers.Input(shape=(28*28,)))
model.add(layers.Dense(512, activation='relu'))
model.add(layers.Dense(10, activation='softmax'))
print(f"4 рубеж пройден в {datetime.now()}")

# Компиляция модели
model.compile(
    optimizer='adam', 
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'])
print(f"5 рубеж пройден в {datetime.now()}")

# Обучение модели
model.fit(train_images, train_labels, epochs=5, batch_size=128)
print(f"6 рубеж пройден в {datetime.now()}")

# Оценка модели
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f"Точность на тестовый данных: {test_acc}")
print(f"7 рубеж пройден в {datetime.now()}")

# Использование модели для предсказания
predictions = model.predict(test_images)
print(np.argmax(predictions[0]))
print(f"8 рубеж пройден в {datetime.now()}")

print(f"9 рубеж начат в {datetime.now()}")
plot_image_predictions(test_images, test_labels, predictions)
print(f"9 рубеж пройден в {datetime.now()}")