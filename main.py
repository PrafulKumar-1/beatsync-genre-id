import pandas as pd
import numpy as np
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Synthetic data generation (replace with actual data loading)
def generate_synthetic_data(num_samples=100):
    genres = ['Pop', 'Rock', 'Electronic', 'Classical']
    data = []
    for i in range(num_samples):
        genre = np.random.choice(genres)
        # Simulate audio features (replace with actual feature extraction)
        mfcc_mean = np.random.normal(loc=0, scale=1) if genre == 'Pop' else np.random.normal(loc=2, scale=1)
        chroma_mean = np.random.normal(loc=0.5, scale=0.2) if genre == 'Rock' else np.random.normal(loc=0.3, scale=0.1)
        spectral_centroid_mean = np.random.normal(loc=1000, scale=200) if genre == 'Electronic' else np.random.normal(loc=500, scale=100)
        tempo = np.random.normal(loc=120, scale=10) if genre == 'Pop' else np.random.normal(loc=100, scale=15)

        data.append([mfcc_mean, chroma_mean, spectral_centroid_mean, tempo, genre])

    df = pd.DataFrame(data, columns=['mfcc_mean', 'chroma_mean', 'spectral_centroid_mean', 'tempo', 'genre'])
    return df

# Feature extraction function (using librosa - example)
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, duration=30) # Load audio file
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        tempo = librosa.beat.tempo(y=y, sr=sr)

        mfcc_mean = np.mean(mfccs, axis=1)
        chroma_mean = np.mean(chroma, axis=0)
        spectral_centroid_mean = np.mean(spectral_centroid, axis=1)
        tempo_mean = np.mean(tempo)

        return mfcc_mean, chroma_mean, spectral_centroid_mean, tempo_mean
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None, None, None, None

# Data preparation
df = generate_synthetic_data(num_samples=200) # Use synthetic data
X = df[['mfcc_mean', 'chroma_mean', 'spectral_centroid_mean', 'tempo']]
y = df['genre']

# Data splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model training
model = GaussianNB()
model.fit(X_train, y_train)

# Model evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(classification_report(y_test, y_pred))

# Example prediction (using synthetic data)
new_data = np.array([[1.2, 0.4, 800, 110]]) # Example audio features
new_data_scaled = scaler.transform(new_data)
prediction = model.predict(new_data_scaled)
print(f"Predicted genre: {prediction[0]}")

# Visualization (example - requires more meaningful data)
# plt.figure(figsize=(10, 6))
# plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test)
# plt.xlabel('MFCC Mean')
# plt.ylabel('Chroma Mean')
# plt.title('Genre Classification')
# plt.colorbar()
# plt.show()