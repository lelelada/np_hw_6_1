import pandas as pd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from urllib.request import urlretrieve
import os
import zipfile
import warnings
# З 'IPython.display import Audio' видалено, оскільки це середовищно-залежний імпорт.

# Пригнічуємо попередження для чистоти виводу
warnings.filterwarnings('ignore')

# --- 1. Функції для обробки даних ---

def generate_spectrogram(y, sr, n_fft=2048, hop_length=512):
    """
    Генерує спектрограму (амплітудний спектр) за допомогою Short-Time Fourier Transform (STFT).
    (Використовує librosa для STFT та логарифмічної шкали)
    """
    # Обчислення спектрограми (комплексні числа)
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    # Перетворення в амплітудний спектр (магнітуда)
    S_mag = np.abs(S)
    # Перетворення в логарифмічний масштаб (децибели) для кращого аналізу
    S_db = librosa.amplitude_to_db(S_mag, ref=np.max)
    return S_db

def pooling(spectrogram_matrix, pool_size=(4, 4)):
    """
    Виконує просте усереднюючий пулінг для зменшення розміру спектрограми.
    """
    rows, cols = spectrogram_matrix.shape
    r_pool, c_pool = pool_size
    
    # Визначаємо новий розмір
    new_rows = rows // r_pool
    new_cols = cols // c_pool
    
    # Обрізаємо матрицю, якщо розміри не кратні pool_size
    trimmed_matrix = spectrogram_matrix[:new_rows * r_pool, :new_cols * c_pool]
    
    # Змінюємо форму та виконуємо усереднення
    pooled_matrix = trimmed_matrix.reshape(
        new_rows, r_pool, new_cols, c_pool
    ).mean(axis=(1, 3))
    
    return pooled_matrix

# --- 2. Основна Логіка Програми ---

# 1. Завантаження та підготовка даних (ОНОВЛЕНИЙ БЛОК ДЛЯ КОРЕКТНОГО ЗАВАНТАЖЕННЯ)
# Використовуємо коректний URL, щоб уникнути зависання
zip_url = "https://github.com/karoldc/esc-50/archive/refs/heads/main.zip" 
zip_file_path = "esc-50-data.zip"
final_data_folder = "ESC-50-master"
extracted_folder_name = "esc-50-main" 

if not os.path.exists(final_data_folder):
    print(f"Спроба завантаження ESC-50 з {zip_url}...")
    try:
        # 1. Завантаження
        urlretrieve(zip_url, zip_file_path)
        print("Завантаження завершено. Розпакування...")

        # 2. Розпакування
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            # Розпаковуємо у поточну директорію, отримуючи 'esc-50-main'
            zip_ref.extractall('.')
        
        # 3. Перейменування розпакованої папки (для відповідності очікуваному шляху 'ESC-50-master')
        if os.path.exists(extracted_folder_name):
            os.rename(extracted_folder_name, final_data_folder)
            print(f"Розпаковано та перейменовано папку в {final_data_folder}.")
        else:
            raise FileNotFoundError(f"Не вдалося знайти розпаковану папку {extracted_folder_name}. Можливо, структура архіву змінилася.")
            
        os.remove(zip_file_path)
    except Exception as e:
        print(f"ПОМИЛКА ЗАВАНТАЖЕННЯ АБО РОЗПАКУВАННЯ: {e}")
        print("Переконайтеся, що ви маєте стабільне інтернет-з'єднання та доступ до GitHub.")
        exit()
else:
    print(f"Дані вже існують у папці: {final_data_folder}. Пропускаємо завантаження.")


# Визначення шляхів до файлів
BASE_DATA_DIR = final_data_folder
df_file_path = os.path.join(BASE_DATA_DIR, "meta", "esc50.csv")
audio_dir = os.path.join(BASE_DATA_DIR, "audio")

# Перевірка наявності файлів
if not os.path.exists(df_file_path) or not os.path.exists(audio_dir):
    print(f"ПОМИЛКА: Не знайдено метафайл або папку audio в {BASE_DATA_DIR}. Перевірте структуру розпакованого архіву.")
    exit()

# Зчитування CSV файлу
metadata = pd.read_csv(df_file_path)
print("Метадані (перші 5 рядків):")
print(metadata.head(5))

# --- Додаткова частина, надана користувачем для перевірки завантаження аудіо ---
audio_file_path_test = os.path.join(audio_dir, "1-59513-A-0.wav")
try:
    y_test, sr_test = librosa.load(audio_file_path_test, sr=None)
    print(f"\nЗавантажено тестовий аудіо файл: {audio_file_path_test}")
    print(f"Довжина аудіо: {len(y_test)} зразків")
    print(f"Частота дискретизації: {sr_test} Гц")
except Exception as e:
    print(f"\nПОМИЛКА: Не вдалося завантажити тестовий аудіо файл ({audio_file_path_test}). Перевірте, чи коректно завантажився архів.")
    print(f"Деталі помилки: {e}")
# --- Кінець додаткової частини ---


# --- Продовження основної логіки ---
target_classes = ['dog', 'chirping_birds']
filtered_data = metadata[metadata['category'].isin(target_classes)].reset_index(drop=True)

print(f"\nКількість зразків для 'dog': {len(filtered_data[filtered_data['category'] == 'dog'])}")
print(f"Кількість зразків для 'chirping_birds': {len(filtered_data[filtered_data['category'] == 'chirping_birds'])}")

features = []
labels = []
N_SAMPLES = 20 # Обмежимо кількість зразків для швидкості виконання

print("\n--- Етапи обробки (2-4): Генерація, Пулінг та Векторизація ---")

for index, row in filtered_data.head(N_SAMPLES).iterrows():
    try:
        # Побудова повного шляху до файлу
        filename = os.path.join(audio_dir, row['filename'])
        
        # Завантаження аудіофайлу
        y, sr = librosa.load(filename, sr=None)
        
        # 2. Генерація спектрограми
        spectrogram_db = generate_spectrogram(y, sr)
        
        # 3. Узагальнення та зменшення розміру спектрограми (Пулінг)
        # Використовуємо розмір пулінгу, щоб отримати компактну матрицю
        pooled_spectrogram = pooling(spectrogram_db, pool_size=(4, 4))
        
        # 4. Перетворення матриці у вектор (Flatten)
        feature_vector = pooled_spectrogram.flatten()
        
        features.append(feature_vector)
        labels.append(row['category'])
        print(f"Обробка {index+1}/{N_SAMPLES}: {row['filename']} -> Розмір вектора: {feature_vector.shape[0]}")
        
    except Exception as e:
        print(f"Помилка при обробці файлу {row['filename']}: {e}")
        continue

# Вирівнювання довжини векторів (необхідно, оскільки аудіо може мати різну тривалість)
# Знайдемо мінімальну довжину вектора. Якщо список пустий (через помилки), ставимо 0.
min_len = min(len(f) for f in features) if features else 0

if min_len == 0:
    print("\nНе вдалося обробити жодного аудіофайлу. Завершення кластеризації.")
    exit()
    
X = np.array([f[:min_len] for f in features])

print(f"\nФінальна матриця ознак (X): {X.shape}")

# Стандартизація даних перед кластеризацією
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Кластеризація за допомогою SpectralClustering
# Очікуємо 2 кластери (dog та chirping_birds)
N_CLUSTERS = 2 
clustering = SpectralClustering(
    n_clusters=N_CLUSTERS, 
    assign_labels='kmeans', 
    random_state=42, 
    n_init=10 # Збільшуємо n_init для стабільності
)

cluster_labels = clustering.fit_predict(X_scaled)

print("\n--- 6. Аналіз отриманих Кластерів ---")

# Зіставлення результатів
results = pd.DataFrame({'Category': labels, 'Cluster': cluster_labels})

# Аналіз розподілу класів по кластерах
cluster_analysis = results.groupby(['Cluster', 'Category']).size().unstack(fill_value=0)

print("\nРозподіл зразків по кластерах:")
print(cluster_analysis)

# 7. Візуалізація для висновку
plt.figure(figsize=(10, 6))
# Присвоєння кольорів для візуалізації
color_map = {0: 'r', 1: 'b', 'dog': 'r', 'chirping_birds': 'b'}
category_colors = [color_map[cat] for cat in labels]
cluster_colors = [color_map[clust] for clust in cluster_labels]

# Використовуємо PCA для зменшення розмірності до 2D для візуалізації
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_colors, marker='o', alpha=0.7)

# Додамо легенду та підписи
scatter1 = plt.scatter([], [], color='r', label='Кластер 0')
scatter2 = plt.scatter([], [], color='b', label='Кластер 1')

plt.title('Результати Spectral Clustering (проєкція PCA)')
plt.xlabel('Головна компонента 1')
plt.ylabel('Головна компонента 2')
plt.legend(handles=[scatter1, scatter2])
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# --- 7. Висновок ---
print("\n--- ВИСНОВОК ---")
# Аналіз результатів
dog_in_cluster_0 = cluster_analysis.loc[0, 'dog'] if 0 in cluster_analysis.index else 0
birds_in_cluster_0 = cluster_analysis.loc[0, 'chirping_birds'] if 0 in cluster_analysis.index else 0

dog_in_cluster_1 = cluster_analysis.loc[1, 'dog'] if 1 in cluster_analysis.index else 0
birds_in_cluster_1 = cluster_analysis.loc[1, 'chirping_birds'] if 1 in cluster_analysis.index else 0

# Визначаємо, чи відбулося чітке розділення
separation_score = (abs(dog_in_cluster_0 - birds_in_cluster_1) + abs(birds_in_cluster_0 - dog_in_cluster_1)) / N_SAMPLES

if separation_score > 0.5: # Умова для "чіткого" розділення
    conclusion = "Кластеризація, заснована на спектральних ознаках, **успішно розділила** більшість зразків 'dog' та 'chirping_birds' у різні кластери. Це свідчить про високу ефективність перетворення Фур'є для вилучення ознак."
else:
    conclusion = "Кластеризація показала **помірне розділення** або **значне змішування** зразків 'dog' та 'chirping_birds'. Це може бути пов'язано з тим, що спектрограми обох звуків мають схожі енергетичні розподіли або обраний метод пулінгу був надто агресивним. Проте, сам факт використання ознак, вилучених через перетворення Фур'є, є ключовим для подальшого аналізу аудіо."

print(conclusion)