import librosa
import soundfile as sf
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class SingleFileTrainer:
    def __init__(self, sr=22050):
        self.sr = sr
        self.hop_length = 512
        
    def create_training_segments(self, audio_file, segment_duration=10, overlap=0.5):
        """
        Create training segments from a single audio file
        """
        print(f"Loading audio file: {audio_file}")
        y, sr = librosa.load(audio_file, sr=self.sr)
        
        segment_samples = int(segment_duration * self.sr)
        hop_samples = int(segment_samples * (1 - overlap))
        
        segments = []
        segment_info = []
        
        for i, start in enumerate(range(0, len(y) - segment_samples, hop_samples)):
            end = start + segment_samples
            segment = y[start:end]
            
            start_time = start / self.sr
            end_time = end / self.sr
            
            segments.append(segment)
            segment_info.append({
                "segment_id": i,
                "start_time": start_time,
                "end_time": end_time,
                "duration": segment_duration
            })
            
        print(f"Created {len(segments)} segments of {segment_duration}s each")
        return segments, segment_info
    
    def manual_chorus_labeling_helper(self, audio_file, output_labels_file):
        """
        Helper function to create labels file for chorus detection
        Analyzes the audio and suggests potential chorus segments
        """
        print("Analyzing audio for potential chorus segments...")
        
        y, sr = librosa.load(audio_file, sr=self.sr)
        
        # Extract features for structural analysis
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Analyze in 15-second windows
        window_duration = 15
        window_samples = window_duration * sr
        
        segments = []
        for start in range(0, len(y) - window_samples, window_samples // 2):
            end = start + window_samples
            start_time = start / sr
            end_time = end / sr
            
            # Extract features for this segment
            segment_chroma = np.mean(chroma[:, start//self.hop_length:end//self.hop_length], axis=1)
            segment_mfcc = np.mean(mfcc[:, start//self.hop_length:end//self.hop_length], axis=1)
            
            segments.append({
                "start": start_time,
                "end": end_time,
                "chroma": segment_chroma.tolist(),
                "mfcc": segment_mfcc.tolist(),
                "is_chorus": False  # You'll need to manually set this
            })
        
        # Create labels template
        filename = os.path.basename(audio_file)
        labels_data = {filename: segments}
        
        with open(output_labels_file, 'w') as f:
            json.dump(labels_data, f, indent=2)
        
        print(f"Labels template created: {output_labels_file}")
        print("Please manually edit the 'is_chorus' field for each segment")
        print("Set 'is_chorus': true for chorus segments, false for others")
        
        return segments
    
    def create_synthetic_vocal_data(self, audio_file, output_dir):
        """
        Create synthetic vocal/instrumental separation for training
        This is a basic approach - ideally you'd have actual isolated vocals
        """
        print("Creating synthetic vocal/instrumental data...")
        
        y, sr = librosa.load(audio_file, sr=self.sr)
        
        # Method 1: Harmonic-Percussive Separation
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        
        # Method 2: Center channel extraction (for stereo files)
        if len(y.shape) > 1:
            y_vocals_center = y[0] - y[1]  # Subtract right from left
        else:
            y_vocals_center = y_harmonic  # Use harmonic component for mono
        
        # Method 3: Frequency filtering for vocal range
        stft = librosa.stft(y)
        freqs = librosa.fft_frequencies(sr=sr)
        
        # Create vocal frequency mask (80Hz - 8kHz)
        vocal_mask = (freqs >= 80) & (freqs <= 8000)
        stft_vocal = stft.copy()
        stft_vocal[~vocal_mask] *= 0.1  # Reduce non-vocal frequencies
        y_vocals_filtered = librosa.istft(stft_vocal)
        
        # Save different versions
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(audio_file))[0]
        
        # Original (mixed)
        mixed_path = os.path.join(output_dir, f"{base_name}_mixed.wav")
        sf.write(mixed_path, y, sr)
        
        # Vocal estimates
        vocal_harmonic_path = os.path.join(output_dir, f"{base_name}_vocals_harmonic.wav")
        sf.write(vocal_harmonic_path, y_harmonic, sr)
        
        if len(y.shape) > 1:
            vocal_center_path = os.path.join(output_dir, f"{base_name}_vocals_center.wav")
            sf.write(vocal_center_path, y_vocals_center, sr)
        
        vocal_filtered_path = os.path.join(output_dir, f"{base_name}_vocals_filtered.wav")
        sf.write(vocal_filtered_path, y_vocals_filtered, sr)
        
        print(f"Synthetic vocal data saved to: {output_dir}")
        
        return {
            "mixed": mixed_path,
            "vocals_harmonic": vocal_harmonic_path,
            "vocals_center": vocal_center_path if len(y.shape) > 1 else None,
            "vocals_filtered": vocal_filtered_path
        }
    
    def augment_single_file(self, audio_file, output_dir, num_augmentations=5):
        """
        Create augmented versions of the audio file for more training data
        """
        print("Creating augmented versions...")
        
        y, sr = librosa.load(audio_file, sr=self.sr)
        
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(audio_file))[0]
        
        augmented_files = []
        
        # Original
        original_path = os.path.join(output_dir, f"{base_name}_original.wav")
        sf.write(original_path, y, sr)
        augmented_files.append(original_path)
        
        for i in range(num_augmentations):
            y_aug = y.copy()
            
            # Random pitch shift (-2 to +2 semitones)
            pitch_shift = np.random.uniform(-2, 2)
            y_aug = librosa.effects.pitch_shift(y_aug, sr=sr, n_steps=pitch_shift)
            
            # Random time stretch (0.9 to 1.1)
            time_stretch = np.random.uniform(0.9, 1.1)
            y_aug = librosa.effects.time_stretch(y_aug, rate=time_stretch)
            
            # Add slight noise
            noise_factor = np.random.uniform(0.001, 0.005)
            noise = np.random.normal(0, noise_factor, len(y_aug))
            y_aug = y_aug + noise
            
            # Random gain adjustment
            gain = np.random.uniform(0.8, 1.2)
            y_aug = y_aug * gain
            
            # Ensure same length as original
            if len(y_aug) > len(y):
                y_aug = y_aug[:len(y)]
            elif len(y_aug) < len(y):
                y_aug = np.pad(y_aug, (0, len(y) - len(y_aug)), 'constant')
            
            aug_path = os.path.join(output_dir, f"{base_name}_aug_{i+1}.wav")
            sf.write(aug_path, y_aug, sr)
            augmented_files.append(aug_path)
        
        print(f"Created {len(augmented_files)} augmented files")
        return augmented_files

def create_labels_for_single_file():
    """
    Interactive function to help create labels for your a.mp3 file
    """
    audio_file = "a.mp3"  # Your file
    
    if not os.path.exists(audio_file):
        print(f"File {audio_file} not found!")
        return
    
    trainer = SingleFileTrainer()
    
    # Create segments and analysis
    segments = trainer.manual_chorus_labeling_helper(audio_file, "a_labels.json")
    
    print("\n" + "="*50)
    print("MANUAL LABELING REQUIRED")
    print("="*50)
    print(f"Please listen to {audio_file} and edit 'a_labels.json'")
    print("For each segment, set 'is_chorus': true if it's a chorus part")
    print("Segment times are provided to help you identify parts")
    print("\nExample of what to edit:")
    print("""
    {
      "start": 30.0,
      "end": 45.0,
      "is_chorus": true    <- Change this to true/false
    }
    """)

def prepare_training_data_from_single_file():
    """
    Complete preparation pipeline for single file
    """
    audio_file = "a.mp3"
    
    trainer = SingleFileTrainer()
    
    # Step 1: Create synthetic vocal data
    print("Step 1: Creating synthetic vocal data...")
    vocal_data = trainer.create_synthetic_vocal_data(audio_file, "vocal_data")
    
    # Step 2: Create augmented versions
    print("Step 2: Creating augmented versions...")
    augmented_files = trainer.augment_single_file(audio_file, "augmented_audio", num_augmentations=10)
    
    # Step 3: Create labels template
    print("Step 3: Creating labels template...")
    trainer.manual_chorus_labeling_helper(audio_file, "a_labels.json")
    
    print("\n" + "="*60)
    print("TRAINING DATA PREPARATION COMPLETE!")
    print("="*60)
    print("Next steps:")
    print("1. Edit 'a_labels.json' to mark chorus segments")
    print("2. Run training with the prepared data")
    print("\nTraining command:")
    print("python vocal_model.py --mode train --input augmented_audio --vocal-dir vocal_data --labels a_labels.json --epochs 100")

def quick_train_from_single_file():
    """
    Quick training setup with minimal manual work
    """
    audio_file = "a.mp3"
    
    # Create basic labels (you'll need to edit this)
    basic_labels = {
        "a.mp3": [
            {"start": 0, "end": 30, "is_chorus": False},
            {"start": 30, "end": 60, "is_chorus": True},    # Assume this is chorus
            {"start": 60, "end": 90, "is_chorus": False},
            {"start": 90, "end": 120, "is_chorus": True},   # Assume this is chorus
            {"start": 120, "end": 150, "is_chorus": False},
            {"start": 150, "end": 180, "is_chorus": True},  # Assume this is chorus
        ]
    }
    
    with open("quick_labels.json", "w") as f:
        json.dump(basic_labels, f, indent=2)
    
    print("Created quick_labels.json with assumed chorus positions")
    print("Please edit the file to match your actual song structure")

if __name__ == "__main__":
    print("Single File Training Setup")
    print("Choose an option:")
    print("1. Full preparation (recommended)")
    print("2. Quick setup with basic labels")
    print("3. Just create labels template")
    
    choice = input("Enter choice (1/2/3): ")
    
    if choice == "1":
        prepare_training_data_from_single_file()
    elif choice == "2":
        quick_train_from_single_file()
    elif choice == "3":
        create_labels_for_single_file()
    else:
        print("Invalid choice")