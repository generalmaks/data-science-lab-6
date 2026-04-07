'''
Приклад застосування штучної нейронної мережі для задачі прогнозування
поведінки числового ряду на основі статистичної вибірки.
Навчання моделі реалізовано з використанням бібліотеки Keras
у середовищі TensorFlow.

ПРИКЛАД - для модельних даних, сформованих на основі функції cos(x)
з нормальним шумом та доданими аномаліями.

Package      Version
------------ --------
numpy        2.4.2
matplotlib   3.10.8
tensorflow   2.21.0
keras        3.13.2
'''

import matplotlib.pyplot as plt
import numpy as np
from keras import Sequential
from keras.layers import Dense

# Для повторюваності результатів
np.random.seed(42)


def model_data(n: int):
    '''
    Моделювання одномірного ряду на основі cos(x)
    з нормальним шумом та доданими аномаліями.

    :return: Значення аргументу, змодельований ряд та індекси аномалій
    '''
    # Середнє значення шуму
    m = 0
    # СКВ шуму
    sigma = 24
    # Частка аномалій
    anomalies_percent = 0.15
    # Межі x
    x_boundary = 20

    # Чистий сигнал
    x = np.linspace(-x_boundary, x_boundary, n)
    clean_data = np.cos(x)

    # Шум
    noise = np.random.normal(m, sigma, n)

    # Дані з шумом
    noisy_data = clean_data + noise

    # Індекси аномалій
    n_anomalies = int(n * anomalies_percent)
    anomaly_indices = np.random.choice(n, size=n_anomalies, replace=False)

    sample_min = noisy_data.min()
    sample_max = noisy_data.max()

    # Фінальний ряд з аномаліями
    modeled_data = noisy_data.copy()
    modeled_data[anomaly_indices] = np.random.uniform(
        low=sample_min,
        high=sample_max,
        size=n_anomalies
    )
    return x, modeled_data, anomaly_indices


def create_windows(data, window_size):
    # Формування вікон для прогнозу наступного значення
    X = []
    y = []

    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)


if __name__ == "__main__":
    # Основні параметри
    n = 8000  # кількість дискретних вимірів
    windows_size = 20  # розмір вікна
    epoch_jump = 10
    n_experiments = 10

    # Генерація даних і показ аномалій
    x, modeled_data, anomaly_indices = model_data(n)
    # Нормалізація даних
    modeled_data = (modeled_data - np.mean(modeled_data)) / np.std(modeled_data)
    plt.figure(figsize=(12, 6))
    plt.plot(x, modeled_data, label="Датасет", alpha=0.7)
    plt.scatter(x[anomaly_indices], modeled_data[anomaly_indices], s=10, label="Anomalies")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Підготовка даних у форматі ковзного вікна
    X, Y = create_windows(modeled_data, windows_size)

    # Розподіл на тренувальні та тестові дані
    train_data_percent = 0.9
    split_index = int(n * train_data_percent)

    X_train = X[:split_index]
    y_train = Y[:split_index]
    X_test = X[split_index:]
    y_test = Y[split_index:]

    # Збереження результатів експериментів
    epoch_list = []
    losses = []
    maes = []
    predictions = []

    for i in range(n_experiments):
        # Кількість епох у поточному експерименті
        epochs = (i + 1) * epoch_jump
        epoch_list.append(epochs)

        # Модель нейронної мережі
        model = Sequential([
            Dense(32, activation='relu', input_shape=(windows_size,)),
            Dense(16, activation='relu'),
            Dense(1)
        ])

        # Налаштування моделі
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])

        model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            # Частина тренувальних даних іде на валідацію
            validation_split=0.1,
            verbose=0
        )

        # Оцінка моделі на тестових даних
        test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
        y_pred = model.predict(X_test, verbose=0).flatten()

        losses.append(test_loss)
        maes.append(test_mae)
        predictions.append((epochs, y_pred))

        print(f"Епохи: {epochs:3d} | Test loss: {test_loss:.4f} | Test MAE: {test_mae:.4f}")

    # Графік залежності помилки від кількості епох
    plt.figure(figsize=(12, 6))
    plt.plot(epoch_list, losses, marker='o', label='MSE')
    plt.plot(epoch_list, maes, marker='s', label='MAE')
    plt.title("Залежність точності прогнозування від кількості епох")
    plt.xlabel("Кількість епох")
    plt.ylabel("Помилка")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Порівняння прогнозів для різної кількості епох
    fig, axes = plt.subplots(5, 2, figsize=(16, 18))
    axes = axes.ravel()

    for idx, (epochs, y_pred) in enumerate(predictions):
        axes[idx].plot(y_test[:300], label="Реальні значення")
        axes[idx].plot(y_pred[:300], label="Прогноз")
        axes[idx].set_title(f"Епохи: {epochs}")
        axes[idx].grid(True)

        if idx == 0:
            axes[idx].legend()

    plt.suptitle("Порівняння прогнозів для різної кількості епох", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.show()
