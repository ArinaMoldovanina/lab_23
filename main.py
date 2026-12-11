# Шаг 1. Посмотрите на пиксели
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

digits = load_digits()
img = digits.images[0]
print('Форма:', img.shape, 'метка:', digits.target[0])
print(img)
print('Число признаков:', img.ravel().size)

# Шаг 2. Примените фильтр
blur = img.copy()
for row in range(1,7):
    for col in range(1,7):
        patch = img[row-1:row+2, col-1:col+2]
        blur[row,col] = patch.mean()
fig, axes = plt.subplots(1,2)
for ax, a, title in zip(axes, [img,blur], ['Original','Blur']):
    ax.imshow(a, cmap='gray', vmin=0, vmax=16)
    ax.set_title(title)
    ax.axis('off')
fig.savefig('pixels.png', dpi=150)
plt.close(fig)

# Шаг 3. Обучите и проверьте распознаватель
X_train, X_test, y_train, y_test = train_test_split(
    digits.data/16, digits.target, test_size=0.25,
    stratify=digits.target, random_state=42)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                      random_state=42, early_stopping=True)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print('Accuracy:', round(accuracy_score(y_test,pred),3))
print('Матрица:', confusion_matrix(y_test,pred))
joblib.dump(model, 'digits_model.joblib')
restored = joblib.load('digits_model.joblib')
print('Первая цифра:', restored.predict(X_test[:1])[0])
wrong = np.flatnonzero(pred != y_test)
if len(wrong):
    i = wrong[0]
    plt.imshow(X_test[i].reshape(8,8), cmap='gray')
    plt.title(f'True {y_test[i]}, predicted {pred[i]}')
    plt.axis('off')
    plt.savefig('mistake.png', dpi=150)
    plt.close()

# ==========================================
# САМОСТОЯТЕЛЬНАЯ ПРАКТИКА
# ==========================================

# --- Задание 1. Другой пиксельный пример ---
print("\n--- Задание 1 ---")
img_8 = digits.images[8]
true_label_8 = digits.target[8]
print(f'Индекс записи: 8, Истинная метка: {true_label_8}')

blur_8 = img_8.copy()
for row in range(1, 7):
    for col in range(1, 7):
        patch = img_8[row-1:row+2, col-1:col+2]
        blur_8[row, col] = patch.mean()

fig, axes = plt.subplots(1, 2)
for ax, a, title in zip(axes, [img_8, blur_8], ['Original 8', 'Blur 8']):
    ax.imshow(a, cmap='gray', vmin=0, vmax=16)
    ax.set_title(title)
    ax.axis('off')
fig.savefig('pixels_8.png', dpi=150)
plt.close(fig)
print('График сохранен в pixels_8.png')


# --- Задание 2. Проверка на изменённой картинке ---
print("\n--- Задание 2 ---")
# Нормализуем и передаем в модель оригинал и сглаженную картинку
pred_img_8 = model.predict((img_8 / 16).reshape(1, -1))[0]
pred_blur_8 = model.predict((blur_8 / 16).reshape(1, -1))[0]

print(f'Истинная метка: {true_label_8}')
print(f'Предсказание для оригинала (img_8): {pred_img_8}')
print(f'Предсказание для сглаженной (blur_8): {pred_blur_8}')


# --- Задание 3. Галерея ошибок ---
print("\n--- Задание 3 ---")
fig, axes = plt.subplots(2, 2, figsize=(6, 6))
axes = axes.ravel()

num_errors = min(4, len(wrong))
for i in range(4):
    if i < num_errors:
        idx = wrong[i]
        # X_test уже нормализован (значения от 0 до 1), поэтому vmax=1
        img_err = X_test[idx].reshape(8, 8)
        true_lbl = y_test[idx]
        pred_lbl = pred[idx]
        
        axes[i].imshow(img_err, cmap='gray', vmin=0, vmax=1)
        axes[i].set_title(f'True: {true_lbl}, Pred: {pred_lbl}')
        axes[i].axis('off')
    else:
        axes[i].axis('off')

plt.tight_layout()
fig.savefig('errors.png', dpi=150)
plt.close(fig)
print('Галерея ошибок сохранена в errors.png')


# --- Мини-челлендж (на оценку «5») ---
print("\n--- Мини-челлендж ---")
inverted_img_8 = 16 - img_8
pred_inverted = model.predict((inverted_img_8 / 16).reshape(1, -1))[0]
print(f'Истинная метка: {true_label_8}')
print(f'Предсказание для инвертированного изображения: {pred_inverted}')
