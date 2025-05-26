import librosa
import soundfile as sf
import numpy as np
import os
import argparse
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import json
import pickle

class SingleFileVocalModel:
    def __init__(self, input_shape=(128, 128, 1)):
        self.input_shape = input_shape
        self.sr = 22050
        self.hop_length = 512
        self.n_fft = 2048
        self.vocal_model = None
        self.chorus_model = None
        self.scaler = StandardScaler()
        
    def prepare_single_file_data(self, audio_file):
        """
        Prepare training data from a single audio file
        Creates synthetic vocal/instrumental separation
        """
        print(f"Preparing data from: {audio_file}")
        
        # Load audio
        y, _ = librosa.load(audio_file, sr=self.sr)
        print(f"Audio loaded: {len(y)} samples, {len(y)/self.sr:.2f} seconds")
        
        # Create different versions for training
        # Method 1: Harmonic-Percussive Separation
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        
        # Method 2: Frequency filtering for vocals
        stft_full = librosa.stft(y, hop_length=self.hop_length)
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        
        # Create vocal frequency mask (fundamental vocal range)
        vocal_mask = (freqs >= 80) & (freqs <= 8000)
        stft_vocal = stft_full.copy()
        stft_vocal[~vocal_mask] *= 0.2  # Reduce non-vocal frequencies
        
        # Get spectrograms
        mixed_spec = np.abs(stft_full)
        vocal_spec = np.abs(stft_vocal)
        
        # Create training pairs
        X, y = [], []
        patch_size = 128
        
        # Generate patches from the spectrogram
        for i in range(0, mixed_spec.shape[1] - patch_size, patch_size // 4):
            for j in range(0, mixed_spec.shape[0] - patch_size, patch_size // 4):
                # Extract patches
                mixed_patch = mixed_spec[j:j+patch_size, i:i+patch_size]
                vocal_patch = vocal_spec[j:j+patch_size, i:i+patch_size]
                
                if mixed_patch.shape == (patch_size, patch_size):
                    # Create vocal mask (target)
                    mask = vocal_patch / (mixed_patch + 1e-8)
                    mask = np.clip(mask, 0, 1)
                    
                    X.append(mixed_patch[..., np.newaxis])
                    y.append(mask[..., np.newaxis])
        
        print(f"Generated {len(X)} training patches")
        return np.array(X), np.array(y)
    
    def prepare_chorus_data_single_file(self, audio_file, labels_file):
        """
        Prepare chorus detection data from single file
        """
        if not os.path.exists(labels_file):
            print(f"Labels file {labels_file} not found. Creating template...")
            self.create_labels_template(audio_file, labels_file)
            return np.array([]), np.array([])
        
        with open(labels_file, 'r') as f:
            labels_data = json.load(f)
        
        filename = os.path.basename(audio_file)
        if filename not in labels_data:
            print(f"No labels found for {filename}")
            return np.array([]), np.array([])
        
        # Load audio
        y, _ = librosa.load(audio_file, sr=self.sr)
        
        X, y_labels = [], []
        
        for segment in labels_data[filename]:
            start_sample = int(segment['start'] * self.sr)
            end_sample = int(segment['end'] * self.sr)
            
            if end_sample <= len(y):
                segment_audio = y[start_sample:end_sample]
                if len(segment_audio) > self.sr:  # At least 1 second
                    features = self.extract_audio_features(segment_audio)
                    X.append(features)
                    y_labels.append(1 if segment['is_chorus'] else 0)
        
        print(f"Generated {len(X)} chorus training samples")
        return np.array(X), np.array(y_labels)
    
    def create_labels_template(self, audio_file, output_file):
        """
        Create a template labels file for manual editing
        """
        y, _ = librosa.load(audio_file, sr=self.sr)
        duration = len(y) / self.sr
        
        # Create 15-second segments
        segments = []
        for start_time in range(0, int(duration), 15):
            end_time = min(start_time + 15, duration)
            segments.append({
                "start": start_time,
                "end": end_time,
                "is_chorus": False  # User needs to edit this
            })
        
        filename = os.path.basename(audio_file)
        labels_data = {filename: segments}
        
        with open(output_file, 'w') as f:
            json.dump(labels_data, f, indent=2)
        
        print(f"Labels template created: {output_file}")
        print("Please edit the file and set 'is_chorus': true for chorus segments")
    
    def build_vocal_extraction_model(self):
        """Build U-Net model for vocal extraction"""
        inputs = keras.Input(shape=self.input_shape)
        
        # Encoder
        conv1 = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
        conv1 = layers.Conv2D(32, 3, activation='relu', padding='same')(conv1)
        pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
        
        conv2 = layers.Conv2D(64, 3, activation='relu', padding='same')(pool1)
        conv2 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv2)
        pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
        
        conv3 = layers.Conv2D(128, 3, activation='relu', padding='same')(pool2)
        conv3 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv3)
        
        # Decoder
        up4 = layers.UpSampling2D(size=(2, 2))(conv3)
        up4 = layers.concatenate([up4, conv2])
        conv4 = layers.Conv2D(64, 3, activation='relu', padding='same')(up4)
        conv4 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv4)
        
        up5 = layers.UpSampling2D(size=(2, 2))(conv4)
        up5 = layers.concatenate([up5, conv1])
        conv5 = layers.Conv2D(32, 3, activation='relu', padding='same')(up5)
        conv5 = layers.Conv2D(32, 3, activation='relu', padding='same')(conv5)
        
        outputs = layers.Conv2D(1, 1, activation='sigmoid')(conv5)
        
        model = keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        self.vocal_model = model
        return model
    
    # def build_chorus_detection_model(self):
    #     """Build model for chorus detection"""
    #     inputs = keras.Input(shape=(39,))
        
    #     x = layers.Dense(64, activation='relu')(inputs)
    #     x = layers.Dropout(0.3)(x)
    #     x = layers.Dense(32, activation='relu')(x)
    #     x = layers.Dropout(0.3)(x)
        
    #     outputs = layers.Dense(1, activation='sigmoid')(x)
        
    #     model = keras.Model(inputs, outputs)
    #     model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
    #     self.chorus_model = model
    #     return model
    def build_chorus_detection_model(self):
        """Build model for chorus detection"""
        # Changed input shape from 39 to 30
        inputs = keras.Input(shape=(30,))  # Matches the 30 features we extract
        
        x = layers.Dense(64, activation='relu')(inputs)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        model = keras.Model(inputs, outputs)
        model.compile(optimizer='adam', 
                    loss='binary_crossentropy',
                    metrics=['accuracy'])
        
        self.chorus_model = model
        return model
    
    def extract_audio_features(self, y):
        """Extract audio features for chorus detection"""
        if len(y) < self.sr:  # Less than 1 second
            y = np.pad(y, (0, self.sr - len(y)), 'constant')
        
        # MFCC features
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=13, hop_length=self.hop_length)
        mfcc_mean = np.mean(mfcc, axis=1)
        
        # Chroma features
        chroma = librosa.feature.chroma_stft(y=y, sr=self.sr, hop_length=self.hop_length)
        chroma_mean = np.mean(chroma, axis=1)
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=self.sr, hop_length=self.hop_length)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sr, hop_length=self.hop_length)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=self.sr, hop_length=self.hop_length)
        zcr = librosa.feature.zero_crossing_rate(y, hop_length=self.hop_length)
        rms = librosa.feature.rms(y=y, hop_length=self.hop_length)
        
        # Combine features
        features = np.concatenate([
            mfcc_mean,          # 13 featuresnormalize_audio
            chroma_mean,        # 12 features
            [np.mean(spectral_centroids)],  # 1
            [np.mean(spectral_rolloff)],    # 1
            [np.mean(spectral_bandwidth)],  # 1
            [np.mean(zcr)],                 # 1
            [np.mean(rms)]                  # 1
        ])  # Total 13+12+1+1+1+1+1=30 features
        
        
        assert len(features) == 30, "Feature count mismatch!"
        return features
    
    def train_vocal_model(self, audio_file, epochs=30):
        """Train vocal extraction model on single file"""
        print("Training vocal extraction model...")
        
        # Prepare data
        X, y = self.prepare_single_file_data(audio_file)
        
        if len(X) == 0:
            print("No training data generated!")
            return None
        
        print(f"Training data shape: {X.shape}, {y.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Build model
        if self.vocal_model is None:
            self.build_vocal_extraction_model()
        
        # Train
        history = self.vocal_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=8,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(patience=5)
            ]
        )
        
        return history
    
    def train_chorus_model(self, audio_file, labels_file, epochs=50):
        """Train chorus detection model"""
        print("Training chorus detection model...")
        
        # Prepare data
        X, y = self.prepare_chorus_data_single_file(audio_file, labels_file)
        
        if len(X) == 0:
            print("No chorus training data available!")
            print(f"Please edit {labels_file} and mark chorus segments")
            return None
        
        print(f"Chorus training data shape: {X.shape}, {y.shape}")
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        if len(X_scaled) < 4:  # Too few samples
            print("Too few training samples. Need at least 4 segments.")
            return None
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Build model
        if self.chorus_model is None:
            self.build_chorus_detection_model()
        
        # Train
        history = self.chorus_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=8,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)
            ]
        )
        
        return history
    
    def extract_vocals(self, audio_file):
        """Extract vocals using trained model"""
        if self.vocal_model is None:
            raise ValueError("Vocal model not trained!")
        
        y, _ = librosa.load(audio_file, sr=self.sr)
        stft_mixed = librosa.stft(y, hop_length=self.hop_length)
        mixed_spec = np.abs(stft_mixed)
        phase = np.angle(stft_mixed)
        
        # Process in patches
        patch_size = 128
        vocal_spec = np.zeros_like(mixed_spec)
        
        for i in range(0, mixed_spec.shape[1] - patch_size + 1, patch_size // 2):
            for j in range(0, mixed_spec.shape[0] - patch_size + 1, patch_size // 2):
                patch = mixed_spec[j:j+patch_size, i:i+patch_size]
                
                if patch.shape == (patch_size, patch_size):
                    patch_input = patch[np.newaxis, ..., np.newaxis]
                    mask_pred = self.vocal_model.predict(patch_input, verbose=0)[0, ..., 0]
                    vocal_spec[j:j+patch_size, i:i+patch_size] = patch * mask_pred
        
        # Convert back to audio
        vocal_complex = vocal_spec * np.exp(1j * phase)
        vocals = librosa.istft(vocal_complex, hop_length=self.hop_length)
        
        return vocals
    
    def detect_chorus(self, audio_file, segment_duration=15):
        """Detect chorus segments"""
        if self.chorus_model is None:
            raise ValueError("Chorus model not trained!")
        
        y, _ = librosa.load(audio_file, sr=self.sr)
        segment_samples = segment_duration * self.sr
        
        chorus_segments = []
        
        for start in range(0, len(y), segment_samples // 2):
            end = min(start + segment_samples, len(y))
            
            if end - start < segment_samples // 2:
                break
            
            segment = y[start:end]
            features = self.extract_audio_features(segment)
            features_scaled = self.scaler.transform([features])
            
            chorus_prob = self.chorus_model.predict(features_scaled, verbose=0)[0][0]
            
            chorus_segments.append({
                'start_time': start / self.sr,
                'end_time': end / self.sr,
                'chorus_probability': float(chorus_prob),
                'is_chorus': chorus_prob > 0.5
            })
        
        return chorus_segments
    
    def save_models(self, model_dir):
        """Save trained models"""
        os.makedirs(model_dir, exist_ok=True)
        
        if self.vocal_model:
            self.vocal_model.save(os.path.join(model_dir, 'vocal_model.h5'))
            print("Vocal model saved")
        
        if self.chorus_model:
            self.chorus_model.save(os.path.join(model_dir, 'chorus_model.h5'))
            print("Chorus model saved")
        
        with open(os.path.join(model_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print(f"Models saved to: {model_dir}")
    
    def load_models(self, model_dir):
        """Load trained models"""
        vocal_path = os.path.join(model_dir, 'vocal_model.h5')
        chorus_path = os.path.join(model_dir, 'chorus_model.h5')
        scaler_path = os.path.join(model_dir, 'scaler.pkl')
        
        if os.path.exists(vocal_path):
            self.vocal_model = keras.models.load_model(vocal_path)
            print("Vocal model loaded")
        
        if os.path.exists(chorus_path):
            self.chorus_model = keras.models.load_model(chorus_path)
            print("Chorus model loaded")
        
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            print("Scaler loaded")

def main():
    parser = argparse.ArgumentParser(description='Single file vocal extraction & chorus detection')
    parser.add_argument('--mode', choices=['train', 'inference', 'prepare'], required=True)
    parser.add_argument('--audio', required=True, help='Audio file (a.mp3)')
    parser.add_argument('--labels', default='labels.json', help='Labels file for chorus detection')
    parser.add_argument('--output', default='output', help='Output directory')
    parser.add_argument('--model-dir', default='models', help='Model directory')
    parser.add_argument('--epochs', type=int, default=30, help='Training epochs')
    
    args = parser.parse_args()
    
    model = SingleFileVocalModel()
    
    if args.mode == 'prepare':
        print("Creating labels template...")
        model.create_labels_template(args.audio, args.labels)
        print(f"Edit {args.labels} to mark chorus segments, then run training")
        
    elif args.mode == 'train':
        print("Training mode")
        
        # Train vocal model
        print("Training vocal extraction...")
        vocal_history = model.train_vocal_model(args.audio, args.epochs)
        
        # Train chorus model
        print("Training chorus detection...")
        chorus_history = model.train_chorus_model(args.audio, args.labels, args.epochs)
        
        # Save models
        model.save_models(args.model_dir)
        
    elif args.mode == 'inference':
        print("Inference mode")
        
        # Load models
        model.load_models(args.model_dir)
        
        # Extract vocals
        if model.vocal_model:
            vocals = model.extract_vocals(args.audio)
            
            # Save vocals
            os.makedirs(args.output, exist_ok=True)
            vocal_path = os.path.join(args.output, 'extracted_vocals.wav')
            sf.write(vocal_path, vocals, model.sr)
            print(f"Vocals saved: {vocal_path}")
        
        # Detect chorus
        if model.chorus_model:
            chorus_segments = model.detect_chorus(args.audio)
            
            # Save results
            results_path = os.path.join(args.output, 'results.json')
            with open(results_path, 'w') as f:
                json.dump(chorus_segments, f, indent=2)
            
            print(f"Chorus detection results: {results_path}")
            
            # Save chorus segments
            for i, segment in enumerate(chorus_segments):
                if segment['is_chorus']:
                    start_sample = int(segment['start_time'] * model.sr)
                    end_sample = int(segment['end_time'] * model.sr)
                    
                    if model.vocal_model and end_sample <= len(vocals):
                        chorus_audio = vocals[start_sample:end_sample]
                        chorus_path = os.path.join(args.output, f'chorus_{i}.wav')
                        sf.write(chorus_path, chorus_audio, model.sr)
                        print(f"Chorus segment saved: {chorus_path}")

if __name__ == "__main__":
    main()