# MELIXA AI Model Documentation

## 🤖 Model Information

### **Model File:** `anti_overfitting_mood_classifier.pkl`

### **Model Specifications:**
- **Model Type:** Anti-Overfitting Mood Classifier
- **Algorithm:** Voting Classifier (Ensemble)
- **Classes:** 4 mood categories
  - `calm`
  - `energetic` 
  - `happy`
  - `sad`
- **Features:** 15 discriminative audio features
- **Model Size:** 244,685 bytes (244 KB)

### **Model Architecture:**
```
🏗️ VotingClassifier (Soft Voting)
├─ Estimator 1: GradientBoostingClassifier
│  ├─ Weight: 2 (higher influence)
│  ├─ Learning Rate: 0.05
│  ├─ Max Depth: 3
│  └─ Estimators: 50
└─ Estimator 2: LogisticRegression
   ├─ Weight: 1 (lower influence)
   ├─ Regularization: C=0.1
   ├─ Solver: liblinear
   └─ Class Weight: balanced
```

## 📊 Feature Extraction Order

### **15 Discriminative Features (Exact Order Required):**
```
 1. tempo_mean               - Average tempo (BPM)
 2. energy_rms_mean         - RMS energy (loudness)
 3. spectral_centroid_mean   - Spectral centroid (brightness)
 4. zero_crossing_rate_mean  - Zero crossing rate (noisiness)
 5. spectral_rolloff_mean    - Spectral rolloff (frequency cutoff)
 6. mfcc_1_mean            - MFCC coefficient 1 (timbre)
 7. mfcc_2_mean            - MFCC coefficient 2 (timbre)
 8. chroma_mean             - Chroma features (harmony)
 9. onset_strength_mean     - Onset strength (rhythm)
10. spectral_contrast_mean   - Spectral contrast (texture)
11. tempo_std               - Tempo variation
12. energy_rms_std          - Energy variation
13. spectral_rolloff_std    - Rolloff variation
14. chroma_std              - Chroma variation
15. onset_strength_std      - Onset variation
```

## 🔧 Technical Requirements

### **Dependencies:**
```python
scikit-learn>=1.3.0
numpy>=1.21.0
pickle (built-in)
```

### **Feature Scaling:**
- **Scaler:** StandardScaler
- **Pre-fitted:** Yes (included in model)
- **Required:** Must scale features with same scaler

### **Audio Processing:**
- **Library:** librosa>=0.10.1
- **Sample Rate:** 22050 Hz (default)
- **Duration:** 30 seconds (first 30 seconds)
- **Format:** MP3, WAV, M4A, FLAC

## 🎯 Usage Instructions

### **Loading Model:**
```python
import pickle

# Load model
with open('anti_overfitting_mood_classifier.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
scaler = model_data['scaler']
classes = model_data['classes']
```

### **Prediction Pipeline:**
```python
import librosa
import numpy as np

def predict_mood(audio_path):
    # 1. Extract 15 features in exact order
    features = extract_15_features(audio_path)
    
    # 2. Scale features
    features_scaled = scaler.transform(features.reshape(1, -1))[0]
    
    # 3. Predict
    mood = model.predict([features_scaled])[0]
    probabilities = model.predict_proba([features_scaled])[0]
    
    return {
        'mood': mood,
        'confidence': np.max(probabilities),
        'probabilities': dict(zip(classes, probabilities))
    }
```

## 📈 Model Performance

### **Training Metrics:**
- **Dataset:** DEAM (1,802 songs)
- **Cross-validation:** 5-fold
- **Accuracy:** ~71.12%
- **Anti-overfitting:** Regularized ensemble
- **Feature selection:** 15 most discriminative

### **Feature Importance:**
```
🎵 Most Important Features:
1. tempo_mean (rhythm)
2. energy_rms_mean (loudness)
3. spectral_centroid_mean (brightness)
4. mfcc_1_mean (timbre)
5. chroma_mean (harmony)
```

## 🔍 Feature Statistics (Training Data)

### **Value Ranges:**
```
📊 Feature Distribution:
├─ Tempo: 11.85-215.33 BPM (μ=119.04, σ=30.01)
├─ Energy: 0.006-0.544 RMS (μ=0.11, σ=0.07)
├─ Spectral Centroid: 245-4863 Hz (μ=1773, σ=669)
├─ Zero Crossing: 0.011-0.418 /sec (μ=0.08, σ=0.04)
├─ Spectral Rolloff: 278-8358 Hz (μ=3660, σ=1524)
├─ MFCC: Wide ranges (μ varies by coefficient)
├─ Chroma: 0.153-0.647 (μ=0.36, σ=0.09)
└─ Onset Strength: 0.344-3.945 (μ=1.35, σ=0.38)
```

## 🚀 Deployment Notes

### **Critical Requirements:**
1. **Feature Order:** MUST be in exact order (1-15)
2. **Scaling:** MUST use same StandardScaler
3. **Audio Processing:** MUST use librosa with same parameters
4. **Missing Features:** Will cause prediction errors
5. **Wrong Order:** Will cause incorrect predictions

### **Compatibility:**
- **Python:** 3.8+
- **Scikit-learn:** 1.3.0+
- **Librosa:** 0.10.1+
- **Scipy:** 1.11.4+ (for librosa compatibility)

### **File Size:** 244 KB (lightweight for deployment)

## 📝 Model History

### **Development:**
- **Created:** Anti-overfitting approach
- **Training:** DEAM dataset with cross-validation
- **Optimization:** Regularized ensemble to prevent overfitting
- **Validation:** Tested on unseen audio samples

### **Version:** 1.0.0 (Production Ready)

---

## 🎉 MELIXA AI Model

**This model powers the MELIXA AI Music Mood Predictor & Smart Playlist Matcher, providing accurate mood classification with anti-overfitting protection.**
