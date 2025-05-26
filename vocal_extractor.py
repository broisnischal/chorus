import librosa
import soundfile as sf
import numpy as np
import os
import argparse
import tensorflow as tf
from tensorflow_hub import KerasLayer
import matplotlib.pyplot as plt
from scipy import signal
import tensorflow_hub as hub
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

class VocalExtractor:
    def __init__(self, model_url=None):
        """
        Initialize the vocal extractor with optional pre-trained model
        """
        self.sr = 22050  # Sample rate
        self.hop_length = 512
        self.model = None
        
        if model_url:
            self.load_separation_model(model_url)
    
    def load_separation_model(self, model_url):
        """Load a pre-trained source separation model from TensorFlow Hub"""
        try:
            self.model = hub.load(model_url)
            print("Model loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def load_audio(self, file_path):
        """Load audio file with librosa"""
        try:
            y, sr = librosa.load(file_path, sr=self.sr)
            return y, sr
        except Exception as e:
            print(f"Error loading audio: {e}")
            return None, None
    
    def extract_vocals_traditional(self, y):
        """
        Traditional vocal extraction using center channel extraction
        Works best with stereo tracks where vocals are centered
        """
        if len(y.shape) == 1:
            # Mono audio - can't use center channel extraction
            return y
        
        # Convert to stereo if needed
        if len(y.shape) == 2 and y.shape[0] == 2:
            # Subtract right channel from left to isolate center vocals
            vocals = y[0] - y[1]
            # Alternative: you can also try (left + right) / 2 for vocal enhancement
            return vocals
        
        return y
    
    def spectral_vocal_extraction(self, y):
        """
        Spectral-based vocal extraction using harmonic-percussive separation
        """
        # Separate harmonic and percussive components
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        
        # Vocals are typically in the harmonic component
        # Apply additional filtering for vocal frequency range (80Hz - 8kHz)
        S = librosa.stft(y_harmonic, hop_length=self.hop_length)
        S_filtered = self.filter_vocal_frequencies(S)
        
        vocals = librosa.istft(S_filtered, hop_length=self.hop_length)
        return vocals
    
    def filter_vocal_frequencies(self, S):
        """Filter frequencies to enhance vocal range"""
        # Get frequency bins
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=2048)
        
        # Create mask for vocal frequency range (80Hz - 8000Hz)
        vocal_mask = (freqs >= 80) & (freqs <= 8000)
        
        # Apply mask
        S_filtered = S.copy()
        S_filtered[~vocal_mask] *= 0.1  # Reduce non-vocal frequencies
        
        return S_filtered
    
    def detect_chorus_segments(self, y, segment_length=30):
        """
        Detect chorus segments using self-similarity analysis
        """
        # Extract chromagram features
        chroma = librosa.feature.chroma_stft(y=y, sr=self.sr, hop_length=self.hop_length)
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, hop_length=self.hop_length, n_mfcc=13)
        
        # Combine features
        features = np.vstack([chroma, mfcc])
        
        # Create sliding windows
        window_size = int(segment_length * self.sr // self.hop_length)
        windows = []
        
        for i in range(0, features.shape[1] - window_size, window_size // 2):
            window = features[:, i:i + window_size]
            windows.append(np.mean(window, axis=1))
        
        if len(windows) < 2:
            return []
        
        # Calculate similarity matrix
        windows = np.array(windows)
        similarity_matrix = cosine_similarity(windows)
        
        # Find repeated sections (potential choruses)
        chorus_candidates = []
        threshold = 0.8
        
        for i in range(len(windows)):
            for j in range(i + 1, len(windows)):
                if similarity_matrix[i, j] > threshold:
                    start_time = i * window_size * self.hop_length / self.sr / 2
                    end_time = (i + 1) * window_size * self.hop_length / self.sr / 2
                    chorus_candidates.append((start_time, end_time, similarity_matrix[i, j]))
        
        return sorted(chorus_candidates, key=lambda x: x[2], reverse=True)
    
    def extract_best_vocal_segments(self, y, vocals, num_segments=3):
        """
        Extract the best vocal segments based on energy and clarity
        """
        # Calculate RMS energy for original and extracted vocals
        vocal_rms = librosa.feature.rms(y=vocals, hop_length=self.hop_length)[0]
        original_rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
        
        # Calculate spectral centroid for vocal clarity
        spectral_centroid = librosa.feature.spectral_centroid(y=vocals, sr=self.sr, hop_length=self.hop_length)[0]
        
        # Segment audio into chunks
        segment_duration = 10  # seconds
        segment_samples = segment_duration * self.sr
        segments = []
        
        for start in range(0, len(vocals), segment_samples):
            end = min(start + segment_samples, len(vocals))
            
            if end - start < segment_samples // 2:  # Skip short segments
                continue
            
            # Calculate metrics for this segment
            start_frame = start // self.hop_length
            end_frame = end // self.hop_length
            
            avg_vocal_energy = np.mean(vocal_rms[start_frame:end_frame])
            avg_spectral_centroid = np.mean(spectral_centroid[start_frame:end_frame])
            
            # Combine metrics (you can adjust weights)
            score = avg_vocal_energy * 0.7 + (avg_spectral_centroid / 5000) * 0.3
            
            segments.append({
                'start_time': start / self.sr,
                'end_time': end / self.sr,
                'score': score,
                'start_sample': start,
                'end_sample': end
            })
        
        # Sort by score and return top segments
        segments.sort(key=lambda x: x['score'], reverse=True)
        return segments[:num_segments]
    
    def process_audio(self, input_path, output_dir):
        """
        Main processing function
        """
        print(f"Processing: {input_path}")
        
        # Load audio
        y, sr = self.load_audio(input_path)
        if y is None:
            return
        
        # Extract vocals using different methods
        vocals_traditional = self.extract_vocals_traditional(y)
        vocals_spectral = self.spectral_vocal_extraction(y)
        
        # Use the spectral method as primary
        vocals = vocals_spectral
        
        # Detect chorus segments
        print("Detecting chorus segments...")
        chorus_segments = self.detect_chorus_segments(y)
        
        # Extract best vocal segments
        print("Extracting best vocal segments...")
        best_segments = self.extract_best_vocal_segments(y, vocals)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        
        # Save full vocal extraction
        vocal_path = os.path.join(output_dir, f"{base_name}_vocals.wav")
        sf.write(vocal_path, vocals, sr)
        print(f"Saved full vocals: {vocal_path}")
        
        # Save chorus segments
        for i, (start, end, score) in enumerate(chorus_segments[:3]):  # Top 3 choruses
            start_sample = int(start * sr)
            end_sample = int(end * sr)
            chorus_audio = vocals[start_sample:end_sample]
            
            chorus_path = os.path.join(output_dir, f"{base_name}_chorus_{i+1}.wav")
            sf.write(chorus_path, chorus_audio, sr)
            print(f"Saved chorus {i+1}: {chorus_path} (similarity: {score:.3f})")
        
        # Save best vocal segments
        for i, segment in enumerate(best_segments):
            segment_audio = vocals[segment['start_sample']:segment['end_sample']]
            segment_path = os.path.join(output_dir, f"{base_name}_best_vocal_{i+1}.wav")
            sf.write(segment_path, segment_audio, sr)
            print(f"Saved best vocal {i+1}: {segment_path} (score: {segment['score']:.3f})")
        
        return {
            'vocals': vocals,
            'chorus_segments': chorus_segments,
            'best_segments': best_segments
        }

def main():
    parser = argparse.ArgumentParser(description='Extract vocals and detect chorus from audio files')
    parser.add_argument('input', help='Input audio file path')
    parser.add_argument('-o', '--output', default='output', help='Output directory')
    parser.add_argument('--model-url', help='TensorFlow Hub model URL for advanced separation')
    
    args = parser.parse_args()
    
    # Initialize extractor
    extractor = VocalExtractor(model_url=args.model_url)
    
    # Process audio
    results = extractor.process_audio(args.input, args.output)
    
    print("Processing complete!")

if __name__ == "__main__":
    main()