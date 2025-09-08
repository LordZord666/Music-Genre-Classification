# music_genre_classifier.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
import librosa
import librosa.display
import warnings
warnings.filterwarnings('ignore')

# Set up paths - using raw string and forward slashes for Windows compatibility
DATASET_PATH = os.path.join(os.getcwd(), r"gtzan_genres\genres_original")
FIGURES_PATH = os.path.join(os.getcwd(), "eda_figures")
os.makedirs(FIGURES_PATH, exist_ok=True)

def extract_features(file_path):
    """Extract audio features from a music file with progress tracking."""
    try:
        print(f"Processing: {os.path.basename(file_path)[:30]}...", end='\r')
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast', duration=30) 
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
        mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate)
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sample_rate)
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sample_rate)
        
        features = np.concatenate([
            np.mean(mfccs.T, axis=0),
            np.var(mfccs.T, axis=0),
            np.mean(chroma.T, axis=0),
            np.var(chroma.T, axis=0),
            np.mean(mel.T, axis=0),
            np.var(mel.T, axis=0),
            np.mean(contrast.T, axis=0),
            np.var(contrast.T, axis=0),
            np.mean(tonnetz.T, axis=0),
            np.var(tonnetz.T, axis=0)
        ])
    except Exception as e:
        print(f"\nError processing {os.path.basename(file_path)}: {str(e)}")
        return None
    
    return features

def load_dataset(dataset_path):
    """Load the dataset and extract features with progress tracking."""
    features = []
    labels = []
    total_files = 0
    processed_files = 0
    
    # First count total files
    for genre_folder in os.listdir(dataset_path):
        genre_path = os.path.join(dataset_path, genre_folder)
        if os.path.isdir(genre_path):
            total_files += len([f for f in os.listdir(genre_path) if f.endswith('.wav')])
    
    print(f"\nFound {total_files} audio files to process")
    
    # Process files
    for genre_folder in os.listdir(dataset_path):
        genre_path = os.path.join(dataset_path, genre_folder)
        if os.path.isdir(genre_path): 
            print(f"\nProcessing genre: {genre_folder}")
            for audio_file in os.listdir(genre_path):
                if audio_file.endswith('.wav'):
                    file_path = os.path.join(genre_path, audio_file)
                    extracted_features = extract_features(file_path)
                    if extracted_features is not None:
                        features.append(extracted_features)
                        labels.append(genre_folder)
                    processed_files += 1
                    print(f"Progress: {processed_files}/{total_files} files ({processed_files/total_files*100:.1f}%)", end='\r')
    
    print("\nFeature extraction complete!")
    return np.array(features), np.array(labels)

def perform_eda(features, labels, figures_path):
    """Perform exploratory data analysis and save visualizations."""
    # Create DataFrame for EDA
    features_df = pd.DataFrame(features)
    features_df['genre'] = labels
    
    print("\nGenerating visualizations...")
    
    # 1. Genre Distribution
    plt.figure(figsize=(12, 6))
    sns.countplot(data=features_df, x='genre')
    plt.title('Distribution of Music Genres in Dataset')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'genre_distribution.png'))
    plt.close()
    
    # 2. Feature Correlation (first 20 features for clarity)
    plt.figure(figsize=(12, 10))
    corr_matrix = features_df.iloc[:, :20].corr()
    sns.heatmap(corr_matrix, cmap='coolwarm', center=0)
    plt.title('Correlation Matrix of First 20 Audio Features')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'feature_correlation.png'))
    plt.close()
    
    # 3. MFCC Comparison
    plt.figure(figsize=(14, 8))
    for genre in features_df['genre'].unique():
        genre_data = features_df[features_df['genre'] == genre]
        plt.plot(genre_data.iloc[:, 0:5].mean(), label=genre)
    plt.title('Comparison of First 5 MFCC Coefficients Across Genres')
    plt.xlabel('MFCC Coefficients')
    plt.ylabel('Mean Value')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'mfcc_comparison.png'))
    plt.close()
    
    # 4. Chroma Feature Distribution
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=features_df, x='genre', y=features_df.columns[80], palette='viridis')
    plt.title('Distribution of Chroma Features Across Genres')
    plt.xlabel('Genre')
    plt.ylabel('Chroma Feature Value')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'chroma_features.png'))
    plt.close()

def train_and_evaluate(X_train, X_test, y_train, y_test, label_encoder):
    """Train and evaluate different classifiers."""
    results = {}
    
    # Scale features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 1. Support Vector Machine
    print("Training SVM...")
    svm = SVC(kernel='rbf', C=10, gamma=0.001, random_state=42)
    svm.fit(X_train_scaled, y_train)
    svm_pred = svm.predict(X_test_scaled)
    results['SVM'] = classification_report(y_test, svm_pred, target_names=label_encoder.classes_, output_dict=True)
    
    # 2. Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    rf.fit(X_train_scaled, y_train)
    rf_pred = rf.predict(X_test_scaled)
    results['Random Forest'] = classification_report(y_test, rf_pred, target_names=label_encoder.classes_, output_dict=True)
    
    # 3. K-Nearest Neighbors
    print("Training KNN...")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    knn_pred = knn.predict(X_test_scaled)
    results['KNN'] = classification_report(y_test, knn_pred, target_names=label_encoder.classes_, output_dict=True)
    
    # Save confusion matrix for best model
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(y_test, rf_pred)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    plt.title('Random Forest Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, 'confusion_matrix.png'))
    plt.close()
    
    return results

def main():
    print("Starting Music Genre Classification...")
    
    # Load dataset
    print("\nLoading dataset and extracting features...")
    features, labels = load_dataset(DATASET_PATH)
    
    # Perform EDA
    print("\nPerforming exploratory data analysis...")
    perform_eda(features, labels, FIGURES_PATH)
    
    # Encode labels
    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels_encoded, test_size=0.2, random_state=42, stratify=labels_encoded
    )
    
    # Train and evaluate models
    print("\nTraining and evaluating models...")
    results = train_and_evaluate(X_train, X_test, y_train, y_test, le)
    
    # Print results
    print("\nClassification Results:")
    for model_name, report in results.items():
        print(f"\n{model_name} Performance:")
        print(f"Accuracy: {report['accuracy']:.2f}")
        print(f"Macro Avg F1-score: {report['macro avg']['f1-score']:.2f}")

if __name__ == "__main__":
    main()