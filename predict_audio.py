import librosa
import numpy as np
import pickle
from tensorflow import keras
import os
import tensorflow as tf # Import tensorflow for sigmoid

# Assume the dummy feature extraction is still there, but its output is
# used with the scaler as intended by the scaler file.
# We will focus on processing the vocal_model's output here.

def extract_30_features(audio_path, sr=22050):
    """
    PLACEHOLDER: Extract 30 features. REPLACE WITH ACTUAL FEATURE EXTRACTION.
    """
    try:
        y, sr = librosa.load(audio_path, sr=sr)

        if len(y) < sr * 2: # Basic check
             return np.zeros((1, 30)) # Return dummy zero features

        # Example dummy feature extraction (REPLACE THIS)
        features = []
        segment_length = int(sr * 0.1)
        num_segments = 30

        if len(y) < segment_length * num_segments:
             return np.zeros((1, 30)) # Return dummy zero features


        for i in range(num_segments):
             start_sample = i * segment_length
             end_sample = start_sample + segment_length
             if end_sample > len(y):
                  end_sample = len(y)
             segment = y[start_sample:end_sample]
             if len(segment) > 0:
                 features.append(np.mean(segment))
             else:
                 features.append(0.0)

        if len(features) != 30:
            return np.zeros((1, 30)) # Return dummy zero features


        features_array = np.array(features).reshape(1, 30)
        return features_array

    except Exception as e:
        print(f"Error during dummy feature extraction: {e}")
        return np.zeros((1, 30)) # Return dummy zero features


def preprocess_audio_for_vocal_model(audio_path, sr=22050, n_fft=2048, hop_length=512, input_shape=(128, 128)):
    """
    Loads audio, calculates a spectrogram, and prepares it for the vocal model.
    """
    try:
        y, sr = librosa.load(audio_path, sr=sr)
    except Exception as e:
        print(f"Error loading audio file: {e}")
        return None

    # Calculate Spectrogram (Mel spectrogram example)
    spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=input_shape[0])
    spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

    # Ensure the spectrogram has the correct width (time steps)
    if spectrogram_db.shape[1] < input_shape[1]:
        padding_width = input_shape[1] - spectrogram_db.shape[1]
        spectrogram_db = np.pad(spectrogram_db, ((0, 0), (0, padding_width)), mode='constant')
    elif spectrogram_db.shape[1] > input_shape[1]:
         spectrogram_db = spectrogram_db[:, :input_shape[1]]

    # Reshape and add dimensions
    preprocessed_data = np.expand_dims(spectrogram_db, axis=-1) # Add channel
    preprocessed_data = np.expand_dims(preprocessed_data, axis=0) # Add batch

    return preprocessed_data


def run_inference(audio_path, vocal_model_path="models/vocal_model.h5", scaler_path="models/scaler.pkl"):
    """
    Runs inference on an audio file and interprets the vocal model output.
    """
    if not os.path.exists(vocal_model_path):
        print(f"Error: Vocal model file not found at {vocal_model_path}")
        return
    if not os.path.exists(scaler_path):
        print(f"Error: Scaler file not found at {scaler_path}")
        return
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at {audio_path}")
        return

    # Load the scaler
    try:
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
    except Exception as e:
        print(f"Error loading scaler: {e}")
        return

    # Load the vocal model
    try:
        vocal_model = keras.models.load_model(vocal_model_path)
        # Inspect the model summary to understand output structure and activation
        # vocal_model.summary()
    except Exception as e:
        print(f"Error loading vocal model: {e}")
        return

    # --- Handle the 30 features and scaler ---
    # If the 30 features are *required* input for the vocal model in a different way,
    # you'll need to integrate them into the vocal_model's input preprocessing.
    # If they are for a separate purpose (like the chorus model), keep this separate.
    features_30 = extract_30_features(audio_path)
    if features_30 is not None:
        try:
            scaled_features = scaler.transform(features_30)
            print("Scaler applied to 30 features.")
            # You would likely use scaled_features here or later, depending on
            # the full model pipeline.
        except Exception as e:
             print(f"Error applying scaler to 30 features: {e}")
    else:
         print("Could not extract 30 features.")

    # --- Process audio for the vocal model (spectrogram) ---
    preprocessed_audio_spectrogram = preprocess_audio_for_vocal_model(audio_path, sr=22050, n_fft=2048, hop_length=512, input_shape=(128, 128))

    if preprocessed_audio_spectrogram is None:
        print("Audio preprocessing for vocal_model failed.")
        return

    # --- Make prediction with the vocal model ---
    try:
        raw_vocal_output = vocal_model.predict(preprocessed_audio_spectrogram)
        print("Vocal model prediction raw output shape:", raw_vocal_output.shape)

        # Assuming frame-wise probabilities and a sigmoid output layer
        # You might need to adjust this based on model.summary()
        # If the last layer is linear, use:
        # vocal_probabilities = tf.sigmoid(raw_vocal_output).numpy()
        vocal_probabilities = raw_vocal_output # Assuming the model already outputs probabilities

        # Squeeze unnecessary dimensions (batch size and the extra channel-like dim)
        vocal_probabilities = np.squeeze(vocal_probabilities)

        print("Squeezed vocal probabilities shape:", vocal_probabilities.shape)

        # --- Interpret the results ---
        if vocal_probabilities.ndim == 1: # Check if it's a 1D array of probabilities per frame
             print("\nInterpreting frame-wise vocal probabilities:")

             # Example interpretations:
             max_prob = np.max(vocal_probabilities)
             mean_prob = np.mean(vocal_probabilities)
             threshold = 0.5 # Example threshold
             frames_above_threshold = np.sum(vocal_probabilities > threshold)
             proportion_above_threshold = frames_above_threshold / len(vocal_probabilities) if len(vocal_probabilities) > 0 else 0

             print(f"Maximum vocal probability across frames: {max_prob:.4f}")
             print(f"Mean vocal probability across frames: {mean_prob:.4f}")
             print(f"Proportion of frames with probability > {threshold}: {proportion_above_threshold:.4f}")

             # You can now use these scores or the frame-wise probabilities
             # for further analysis or decision making (e.g., if mean_prob > X, consider it vocal).

        elif vocal_probabilities.ndim == 0: # Check if it's a single overall probability
             print("\nInterpreting overall vocal probability:")
             print(f"Overall vocal probability: {vocal_probabilities:.4f}")
             # Use this single probability directly.

        else:
             print("\nUnexpected vocal probabilities shape. Cannot interpret easily.")
             print(f"Output shape after squeezing: {vocal_probabilities.shape}")


    except Exception as e:
        print(f"Error during vocal model prediction or interpretation: {e}")


if __name__ == "__main__":
    run_inference("a.mp3")
