import os
# Disable GPU to avoid CUDA errors if you don't have a proper CUDA setup
# Remove or comment this line if you want to try and use your GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
import librosa
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import soundfile as sf # Make sure you have this installed: pip install soundfile

class VocalProcessor:
    def __init__(self, model_dir='models'):
        self.sr = 22050
        # These should match the parameters used during model training
        self.hop_length = 512
        self.n_fft = 2048
        self.spectrogram_patch_size = 128 # Matches vocal_model input (128, 128, 1)

        # Check if model and scaler files exist
        vocal_model_path = os.path.join(model_dir, 'vocal_model.h5')
        chorus_model_path = os.path.join(model_dir, 'chorus_model.h5')
        scaler_path = os.path.join(model_dir, 'scaler.pkl')

        if not os.path.exists(vocal_model_path):
            raise FileNotFoundError(f"Vocal model file not found at {vocal_model_path}")
        if not os.path.exists(chorus_model_path):
            raise FileNotFoundError(f"Chorus model file not found at {chorus_model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found at {scaler_path}")

        # Load models (handle potential warnings)
        try:
            self.vocal_model = tf.keras.models.load_model(vocal_model_path)
            print("Vocal model loaded successfully.")
            # Optional: print summary to understand vocal model's expected input/output
            # print("Vocal Model Summary:")
            # self.vocal_model.summary()
        except Exception as e:
            print(f"Error loading vocal model: {e}")
            self.vocal_model = None # Set to None if loading fails

        try:
            self.chorus_model = tf.keras.models.load_model(chorus_model_path)
            print("Chorus model loaded successfully.")
            # Optional: print summary to understand chorus model's expected input/output
            # print("Chorus Model Summary:")
            # self.chorus_model.summary()
        except Exception as e:
            print(f"Error loading chorus model: {e}")
            self.chorus_model = None # Set to None if loading fails

        # Load scaler
        try:
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            print("Scaler loaded successfully.")
            if hasattr(self.scaler, 'n_features_in_'):
                 print(f"Scaler expects {self.scaler.n_features_in_} features.")
        except Exception as e:
            print(f"Error loading scaler: {e}")
            self.scaler = None # Set to None if loading fails


    def _extract_audio_features(self, y):
        """
        Extracts 30 features from a single audio signal 'y'.
        This implementation assumes the scaler was trained on a concatenation
        of these specific features and their means.

        Args:
            y (np.ndarray): Audio time series.

        Returns:
            np.ndarray: A numpy array of shape (30,) containing the extracted features,
                        or None if feature extraction fails.
        """
        try:
            # Ensure y is long enough for feature calculation
            if len(y) < self.n_fft:
                 # print("Warning: Audio segment too short for feature calculation.")
                 return np.zeros(30, dtype=np.float32) # Return zero features as a fallback


            # MFCC (13 features)
            mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc, axis=1) # Shape (13,)

            # Chroma (12 features)
            chroma = librosa.feature.chroma_stft(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)
            chroma_mean = np.mean(chroma, axis=1) # Shape (12,)

            # Spectral features (5 features) - handle potential errors if audio is too short
            try:
                centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)[0])
            except:
                 centroid = 0.0
            try:
                rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)[0])
            except:
                 rolloff = 0.0
            try:
                 bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)[0])
            except:
                 bandwidth = 0.0
            try:
                 zcr = np.mean(librosa.feature.zero_crossing_rate(y=y, hop_length=self.hop_length)[0])
            except:
                 zcr = 0.0
            try:
                 rms = np.mean(librosa.feature.rms(y=y, frame_length=self.n_fft, hop_length=self.hop_length)[0])
            except:
                 rms = 0.0

            features = np.concatenate([
                mfcc_mean,       # 13 features
                chroma_mean,     # 12 features
                [centroid],      # 1 feature
                [rolloff],       # 1 feature
                [bandwidth],     # 1 feature
                [zcr],           # 1 feature
                [rms]            # 1 feature
            ]) # Total = 13 + 12 + 5 = 30 features

            if len(features) != 30:
                 print(f"Error in feature extraction: Expected 30 features, got {len(features)}")
                 return np.zeros(30, dtype=np.float32) # Return zeros if feature count is wrong


            return features.astype(np.float32) # Ensure data type is float

        except Exception as e:
            print(f"Error during _extract_audio_features: {e}")
            return np.zeros(30, dtype=np.float32) # Return zeros on error


    def predict_chorus(self, audio_path):
        """Predict chorus probability for the entire audio file."""
        if self.chorus_model is None or self.scaler is None:
            print("Chorus model or scaler not loaded. Cannot predict chorus.")
            return None

        if not os.path.exists(audio_path):
             print(f"Error: Audio file not found at {audio_path} for chorus prediction.")
             return None

        try:
            y, _ = librosa.load(audio_path, sr=self.sr)
        except Exception as e:
            print(f"Error loading audio file for chorus prediction: {e}")
            return None

        # Use the _extract_audio_features method which is designed for the scaler
        features_30 = self._extract_audio_features(y)

        if features_30 is None or len(features_30) != 30:
             print("Failed to extract 30 features for chorus prediction.")
             return None

        # Scale the 30 features (reshape to (1, 30) for the scaler)
        try:
             scaled_features = self.scaler.transform(features_30.reshape(1, -1))
             # The scaler returns a (1, 30) array
        except ValueError as e:
             print(f"Error applying scaler in predict_chorus: {e}")
             print(f"Shape of features_30: {features_30.shape}")
             if hasattr(self.scaler, 'n_features_in_'):
                  print(f"Expected features by scaler: {self.scaler.n_features_in_}")
             return None
        except Exception as e:
            print(f"Error applying scaler in predict_chorus: {e}")
            return None


        # Predict using the chorus model
        try:
            # The chorus model expects the scaled 30 features
            # Assuming the chorus model outputs a single probability (e.g., sigmoid activation)
            chorus_prob = self.chorus_model.predict(scaled_features, verbose=0)[0][0]
            return float(chorus_prob) # Ensure it's a standard float
        except Exception as e:
            print(f"Error during chorus model prediction: {e}")
            return None

    def extract_vocals(self, audio_path, output_path):
        """
        Extracts vocals using the vocal model and saves to output_path.

        Args:
            audio_path (str): Path to the input audio file.
            output_path (str): Path to save the extracted vocals.
        """
        if self.vocal_model is None:
            print("Vocal model not loaded. Cannot extract vocals.")
            return

        if not os.path.exists(audio_path):
             print(f"Error: Audio file not found at {audio_path} for vocal extraction.")
             return

        try:
            y, sr = librosa.load(audio_path, sr=self.sr)
        except Exception as e:
            print(f"Error loading audio file for vocal extraction: {e}")
            return

        # Compute STFT
        stft = librosa.stft(y, hop_length=self.hop_length, n_fft=self.n_fft)
        mag, phase = librosa.magphase(stft)

        # Placeholder for the predicted magnitude mask from the vocal model
        # This will accumulate predictions from overlapping patches.
        vocal_mag_mask_sum = np.zeros_like(mag)
        # This will count how many predictions contributed to each point
        overlap_count = np.zeros_like(mag, dtype=int)

        patch_size = self.spectrogram_patch_size
        step_size = patch_size // 2 # 50% overlap

        print(f"Processing spectrogram patches ({patch_size}x{patch_size}) with {step_size} step size...")

        # Iterate through spectrogram patches
        for i in range(0, mag.shape[1] - patch_size + 1, step_size):
            for j in range(0, mag.shape[0] - patch_size + 1, step_size):
                patch = mag[j:j+patch_size, i:i+patch_size]

                if patch.shape == (patch_size, patch_size):
                    # *** CRITICAL STEP: Spectrogram Scaling/Normalization ***
                    # You need to apply the SAME scaling/normalization method to this
                    # 'patch' that was used during the vocal model's training.
                    # If the original training normalized each patch (e.g., to 0-1 or unit variance),
                    # implement that here.
                    # If the training standardized the entire dataset and applied a single scaler,
                    # you might need the mean and std from the training data.
                    #
                    # PLACEHOLDER: Applying log-scaling as a common practice, but this
                    # might not be what your model expects.
                    # scaled_patch = np.log1p(patch) # Example: log-scaling
                    # Another common approach is Min-Max scaling per patch or globally.
                    # If StandardScaler was used on flattened spectrograms during training,
                    # you might need a different scaler or approach here.

                    # For now, let's assume the model might work with log-scaled magnitude
                    # or that no scaling was applied (less likely).
                    # YOU NEED TO REPLACE THIS WITH THE CORRECT SCALING METHOD.
                    scaled_patch = np.log1p(patch) # Example placeholder scaling

                    # Reshape for model input (batch_size, height, width, channels)
                    model_input = scaled_patch.reshape(1, patch_size, patch_size, 1).astype(np.float32) # Ensure float32

                    try:
                        # Predict the mask for this patch
                        # Assuming the vocal model outputs a magnitude mask (0-1 values)
                        predicted_mask_patch = self.vocal_model.predict(model_input, verbose=0)[0, ..., 0] # Get rid of batch and channel dims
                         # Ensure the mask is between 0 and 1
                        predicted_mask_patch = np.clip(predicted_mask_patch, 0.0, 1.0)

                        # Accumulate the prediction and count overlaps for averaging
                        vocal_mag_mask_sum[j:j+patch_size, i:i+patch_size] += predicted_mask_patch
                        overlap_count[j:j+patch_size, i:i+patch_size] += 1

                    except Exception as e:
                        print(f"Error during vocal model prediction for patch ({i},{j}): {e}")
                        # Continue processing other patches even if one fails

        # Avoid division by zero in areas with no overlap
        overlap_count[overlap_count == 0] = 1

        # Calculate the average mask by dividing the sum by the count
        average_vocal_mag_mask = vocal_mag_mask_sum / overlap_count

        # Reconstruct the vocal spectrogram by applying the mask to the original magnitude
        vocal_spectrogram = average_vocal_mag_mask * mag

        # Reconstruct audio from the masked spectrogram and original phase
        try:
            print(f"Reconstructing audio and saving to {output_path}...")
            vocals_y = librosa.istft(vocal_spectrogram * phase, hop_length=self.hop_length)
            sf.write(output_path, vocals_y, self.sr)
            print("Vocals extracted successfully.")
        except Exception as e:
            print(f"Error during audio reconstruction or saving: {e}")


# Usage example
if __name__ == "__main__":
    audio_file = "a.mp3" # Make sure this file exists

    try:
        processor = VocalProcessor(model_dir='models')

        # Example 1: Detect chorus probability
        chorus_prob = processor.predict_chorus(audio_file)
        if chorus_prob is not None:
            print(f"Chorus probability: {chorus_prob:.4f}") # Increased precision for better viewing

        # Example 2: Extract vocals
        vocal_output_file = "vocals.wav"
        processor.extract_vocals(audio_file, vocal_output_file)

    except FileNotFoundError as e:
        print(f"Initialization error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

