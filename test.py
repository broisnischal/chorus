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

def apply_dynamic_volume(audio, sr, effect_type='fade_in_out', intensity=0.8):
    """
    Apply dynamic volume effects to audio.
    
    Args:
        audio (np.ndarray): Audio signal
        sr (int): Sample rate
        effect_type (str): Type of effect ('fade_in_out', 'crescendo', 'diminuendo', 'wave')
        intensity (float): Effect intensity (0-1)
    
    Returns:
        np.ndarray: Audio with volume effects applied
    """
    audio_length = len(audio)
    
    if effect_type == 'fade_in_out':
        # Create fade-in and fade-out curves
        fade_duration = int(sr * 2.0)  # 2 seconds fade
        fade_in = np.linspace(0, 1, fade_duration)
        fade_out = np.linspace(1, 0, fade_duration)
        
        # Apply fade-in
        if audio_length > fade_duration:
            audio[:fade_duration] *= fade_in
            
        # Apply fade-out
        if audio_length > fade_duration:
            audio[-fade_duration:] *= fade_out
            
    elif effect_type == 'crescendo':
        # Gradually increase volume
        volume_curve = np.linspace(0.3, 1.0, audio_length)
        audio *= volume_curve * intensity + (1 - intensity)
        
    elif effect_type == 'diminuendo':
        # Gradually decrease volume
        volume_curve = np.linspace(1.0, 0.3, audio_length)
        audio *= volume_curve * intensity + (1 - intensity)
        
    elif effect_type == 'wave':
        # Create wave-like volume changes
        time = np.linspace(0, len(audio)/sr, len(audio))
        volume_wave = 0.5 + 0.5 * np.sin(2 * np.pi * 0.1 * time)  # 0.1 Hz wave
        audio *= volume_wave * intensity + (1 - intensity)
        
    elif effect_type == 'dynamic_range':
        # Enhance dynamic range based on energy
        frame_size = int(sr * 0.1)  # 100ms frames
        enhanced_audio = audio.copy()
        
        for i in range(0, len(audio) - frame_size, frame_size // 2):
            frame = audio[i:i + frame_size]
            energy = np.sqrt(np.mean(frame**2))
            
            # Boost high energy sections, reduce low energy sections
            if energy > 0.1:
                multiplier = 1.0 + (energy - 0.1) * intensity
            else:
                multiplier = 0.5 + energy * 5 * intensity
                
            enhanced_audio[i:i + frame_size] *= multiplier
            
        audio = enhanced_audio
    
    return np.clip(audio, -1.0, 1.0)

def advanced_vocal_separation(y, sr, method='spectral_masking'):
    """
    Advanced vocal separation using multiple techniques.
    
    Args:
        y (np.ndarray): Audio signal
        sr (int): Sample rate
        method (str): Separation method
    
    Returns:
        tuple: (vocals, instrumental)
    """
    # Ensure mono
    if len(y.shape) > 1:
        y = np.mean(y, axis=1)
    
    if method == 'spectral_masking':
        return separate_with_spectral_masking(y, sr)
    elif method == 'harmonic_separation':
        return separate_with_harmonic_analysis(y, sr)
    elif method == 'median_filter':
        return separate_with_median_filter(y, sr)
    else:
        return separate_with_filter(y, sr, improved=True)

def separate_with_spectral_masking(y, sr):
    """
    Enhanced spectral masking for vocal separation.
    """
    # Compute STFT
    D = librosa.stft(y, n_fft=2048, hop_length=512)
    magnitude = np.abs(D)
    phase = np.angle(D)
    
    # Compute spectral features for vocal detection
    spectral_centroid = librosa.feature.spectral_centroid(S=magnitude, sr=sr)
    spectral_rolloff = librosa.feature.spectral_rolloff(S=magnitude, sr=sr)
    spectral_contrast = librosa.feature.spectral_contrast(S=magnitude, sr=sr)
    
    # Create vocal mask based on spectral characteristics
    vocal_mask = np.zeros_like(magnitude)
    
    # Vocals typically have:
    # - Mid-range frequencies (300-3400 Hz)
    # - High spectral contrast
    # - Consistent spectral centroid
    
    freq_bins = librosa.fft_frequencies(sr=sr, n_fft=2048)
    vocal_freq_range = (freq_bins >= 300) & (freq_bins <= 3400)
    
    for t in range(magnitude.shape[1]):
        # Get spectral features for this frame
        centroid = spectral_centroid[0, t] if t < spectral_centroid.shape[1] else spectral_centroid[0, -1]
        contrast = np.mean(spectral_contrast[:, t]) if t < spectral_contrast.shape[1] else np.mean(spectral_contrast[:, -1])
        
        # Create mask based on vocal characteristics
        freq_mask = vocal_freq_range.astype(float)
        
        # Enhance mask where spectral features suggest vocals
        if 1000 < centroid < 2500 and contrast > 20:
            freq_mask *= 1.5
        
        # Apply harmonic enhancement
        for harmonic in [2, 3, 4]:
            harm_freq = freq_bins * harmonic
            harm_mask = (harm_freq >= 300) & (harm_freq <= 3400)
            freq_mask[harm_mask] *= 1.2
        
        vocal_mask[:, t] = np.clip(freq_mask, 0, 1)
    
    # Smooth mask temporally
    vocal_mask = signal.medfilt2d(vocal_mask, kernel_size=(3, 5))
    
    # Apply soft masking
    vocal_magnitude = magnitude * vocal_mask
    instrumental_magnitude = magnitude * (1 - vocal_mask * 0.8)  # Leave some vocals in instrumental
    
    # Reconstruct audio
    vocal_stft = vocal_magnitude * np.exp(1j * phase)
    instrumental_stft = instrumental_magnitude * np.exp(1j * phase)
    
    vocals = librosa.istft(vocal_stft, hop_length=512)
    instrumental = librosa.istft(instrumental_stft, hop_length=512)
    
    return vocals, instrumental

def separate_with_harmonic_analysis(y, sr):
    """
    Vocal separation using harmonic-percussive separation and pitch tracking.
    """
    # Separate harmonic and percussive components
    y_harmonic, y_percussive = librosa.effects.hpss(y, margin=(1.0, 5.0))
    
    # Extract pitch information (vocals have consistent pitch)
    pitches, magnitudes = librosa.piptrack(y=y_harmonic, sr=sr, threshold=0.1)
    
    # Create time-varying filter based on pitch content
    D_harm = librosa.stft(y_harmonic)
    magnitude = np.abs(D_harm)
    phase = np.angle(D_harm)
    
    # Create vocal mask based on pitch consistency
    vocal_mask = np.zeros_like(magnitude)
    
    for t in range(magnitude.shape[1]):
        # Find dominant pitches in this frame
        frame_pitches = pitches[:, t]
        frame_magnitudes = magnitudes[:, t]
        
        # Get significant pitches
        significant = frame_magnitudes > (np.max(frame_magnitudes) * 0.3)
        if np.any(significant):
            dominant_pitches = frame_pitches[significant]
            
            # Create mask for vocal frequencies
            for pitch in dominant_pitches:
                if 80 < pitch < 800:  # Typical vocal pitch range
                    # Find frequency bin for this pitch
                    freq_bin = int(pitch * 2048 / sr)
                    if freq_bin < vocal_mask.shape[0]:
                        # Enhance this frequency and its harmonics
                        vocal_mask[freq_bin, t] = 1.0
                        for harmonic in [2, 3, 4]:
                            harm_bin = int(pitch * harmonic * 2048 / sr)
                            if harm_bin < vocal_mask.shape[0]:
                                vocal_mask[harm_bin, t] = 0.8
    
    # Apply additional frequency-based filtering
    freq_bins = librosa.fft_frequencies(sr=sr, n_fft=2048)
    vocal_freq_boost = ((freq_bins >= 200) & (freq_bins <= 2000)).astype(float)
    
    for t in range(vocal_mask.shape[1]):
        vocal_mask[:, t] = np.maximum(vocal_mask[:, t], vocal_freq_boost * 0.3)
    
    # Smooth and apply mask
    vocal_mask = signal.medfilt2d(vocal_mask, kernel_size=(3, 5))
    
    vocal_magnitude = magnitude * vocal_mask
    instrumental_magnitude = magnitude * (1 - vocal_mask * 0.7)
    
    # Reconstruct
    vocal_stft = vocal_magnitude * np.exp(1j * phase)
    instrumental_stft = instrumental_magnitude * np.exp(1j * phase)
    
    vocals = librosa.istft(vocal_stft)
    instrumental = librosa.istft(instrumental_stft)
    
    # Add some percussive content back to instrumental
    instrumental += y_percussive * 0.8
    
    return vocals, instrumental

def separate_with_median_filter(y, sr):
    """
    Vocal separation using median filtering technique.
    """
    # Convert to STFT
    D = librosa.stft(y, n_fft=2048, hop_length=512)
    magnitude = np.abs(D)
    phase = np.angle(D)
    
    # Apply median filter along time axis to extract stable components (vocals)
    # Vocals tend to be more stable over time compared to instruments
    median_filtered = signal.medfilt2d(magnitude, kernel_size=(1, 17))  # Filter along time
    
    # Create masks
    stable_mask = median_filtered / (magnitude + 1e-8)
    stable_mask = np.clip(stable_mask, 0, 1)
    
    # Enhance vocal frequencies
    freq_bins = librosa.fft_frequencies(sr=sr, n_fft=2048)
    vocal_boost = ((freq_bins >= 200) & (freq_bins <= 2500)).astype(float)
    
    for t in range(stable_mask.shape[1]):
        stable_mask[:, t] *= (1 + vocal_boost * 0.5)
    
    stable_mask = np.clip(stable_mask, 0, 1)
    
    # Apply masks
    vocal_magnitude = magnitude * stable_mask
    instrumental_magnitude = magnitude * (1 - stable_mask * 0.6)
    
    # Reconstruct
    vocal_stft = vocal_magnitude * np.exp(1j * phase)
    instrumental_stft = instrumental_magnitude * np.exp(1j * phase)
    
    vocals = librosa.istft(vocal_stft)
    instrumental = librosa.istft(instrumental_stft)
    
    return vocals, instrumental

def normalize_audio(y, target_dBFS=-18, method='peak'):
    """
    Normalize audio to target dBFS level.
    
    Args:
        y (np.ndarray): Audio signal
        target_dBFS (float): Target loudness in dBFS
        method (str): Normalization method ('peak' or 'rms')
    
    Returns:
        np.ndarray: Normalized audio
    """
    if method == 'peak':
        # Peak normalization
        peak = np.max(np.abs(y))
        return y * (10**(target_dBFS/20)) / (peak + 1e-8)
    elif method == 'rms':
        # RMS-based normalization
        rms = np.sqrt(np.mean(y**2))
        target_linear = 10**(target_dBFS/20)
        return y * (target_linear / (rms + 1e-8))
    else:
        # Use librosa's built-in normalization
        return librosa.util.normalize(y, axis=0)

def enhance_vocal_quality(vocals, sr):
    """
    Post-process vocals to enhance quality.
    """
    # Noise reduction
    vocals = reduce_noise_advanced(vocals, sr)
    
    # Dynamic range compression
    vocals = apply_compression(vocals, threshold=0.3, ratio=3.0)
    
    # EQ enhancement for vocals
    vocals = apply_vocal_eq(vocals, sr)
    
    # Normalize
    vocals = normalize_audio(vocals, target_dBFS=-18)
    
    return vocals

def reduce_noise_advanced(y, sr, noise_factor=0.02):
    """
    Advanced noise reduction using spectral gating and Wiener filtering.
    """
    # Compute STFT
    D = librosa.stft(y, n_fft=2048, hop_length=512)
    magnitude = np.abs(D)
    phase = np.angle(D)
    
    # Estimate noise from quiet sections
    energy = np.mean(magnitude, axis=0)
    noise_threshold = np.percentile(energy, 10)
    noise_frames = energy < noise_threshold
    
    if np.any(noise_frames):
        noise_profile = np.mean(magnitude[:, noise_frames], axis=1, keepdims=True)
    else:
        noise_profile = np.mean(magnitude[:, :10], axis=1, keepdims=True)
    
    # Apply Wiener-like filtering
    noise_estimate = noise_profile * noise_factor
    clean_magnitude = magnitude * (magnitude**2) / (magnitude**2 + noise_estimate**2)
    
    # Reconstruct
    clean_D = clean_magnitude * np.exp(1j * phase)
    y_clean = librosa.istft(clean_D)
    
    return y_clean

def apply_compression(y, threshold=0.3, ratio=4.0, attack=0.01, release=0.1, sr=22050):
    """
    Apply dynamic range compression to audio.
    """
    # Convert times to samples
    attack_samples = int(attack * sr)
    release_samples = int(release * sr)
    
    # Envelope follower
    envelope = np.abs(y)
    smoothed_envelope = np.zeros_like(envelope)
    
    for i in range(1, len(envelope)):
        if envelope[i] > smoothed_envelope[i-1]:
            # Attack
            alpha = 1 - np.exp(-1 / attack_samples)
        else:
            # Release
            alpha = 1 - np.exp(-1 / release_samples)
        
        smoothed_envelope[i] = alpha * envelope[i] + (1 - alpha) * smoothed_envelope[i-1]
    
    # Calculate gain reduction
    gain_reduction = np.ones_like(smoothed_envelope)
    over_threshold = smoothed_envelope > threshold
    gain_reduction[over_threshold] = threshold / smoothed_envelope[over_threshold]
    gain_reduction[over_threshold] = np.power(gain_reduction[over_threshold], 1/ratio - 1)
    
    return y * gain_reduction

def apply_vocal_eq(y, sr):
    """
    Apply EQ specifically designed for vocals.
    """
    # High-pass filter to remove low rumble
    b_hp, a_hp = signal.butter(2, 80/(sr/2), btype='highpass')
    y = signal.filtfilt(b_hp, a_hp, y)
    
    # Presence boost around 2-5kHz
    nyquist = sr / 2
    low = 2000 / nyquist
    high = 5000 / nyquist
    b_boost, a_boost = signal.butter(2, [low, high], btype='bandpass')
    boost_signal = signal.filtfilt(b_boost, a_boost, y)
    y = y + boost_signal * 0.3  # Add 30% of the boosted signal
    
    # De-ess (reduce harsh sibilants around 6-8kHz)
    low_sib = 6000 / nyquist
    high_sib = 8000 / nyquist
    b_sib, a_sib = signal.butter(2, [low_sib, high_sib], btype='bandpass')
    sibilant_signal = signal.filtfilt(b_sib, a_sib, y)
    
    # Compress sibilants
    sibilant_compressed = apply_compression(sibilant_signal, threshold=0.2, ratio=6.0)
    y = y - sibilant_signal + sibilant_compressed
    
    return y

def extract_best_vocals_enhanced(audio_path, output_dir="outputs", segment_duration=15, 
                                vocal_threshold=0.5, energy_percentile=80, 
                                volume_effect='dynamic_range', plot_analysis=True):
    """
    Enhanced vocal extraction with better isolation and dynamic effects.
    """
    print(f"Processing file: {audio_path}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load audio
    y, sr = librosa.load(audio_path, sr=None)
    print(f"Audio loaded: {len(y)/sr:.2f} seconds at {sr}Hz")
    
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    
    # Extract enhanced features for better vocal detection
    hop_length = 512
    
    # 1. Spectral features
    S = np.abs(librosa.stft(y, hop_length=hop_length))
    mel_spec = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=128)
    
    # 2. Vocal-specific features
    spectral_centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    spectral_contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    spectral_rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)[0]
    
    # 3. Harmonic analysis
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    harmonic_energy = librosa.feature.rms(y=y_harmonic, hop_length=hop_length)[0]
    
    # 4. Pitch tracking for vocal detection
    pitches, magnitudes = librosa.piptrack(y=y_harmonic, sr=sr, threshold=0.1)
    pitch_strength = np.max(magnitudes, axis=0)
    
    # Enhanced vocal score calculation
    # Focus on mid-frequency content where vocals reside
    vocal_freq_energy = np.mean(mel_spec[20:60, :], axis=0)  # ~300-2000 Hz range
    if np.max(vocal_freq_energy) > 0:
        vocal_freq_energy = vocal_freq_energy / np.max(vocal_freq_energy)
    
    # Spectral characteristics
    vocal_centroid_score = np.zeros_like(spectral_centroid)
    optimal_centroid_range = (spectral_centroid > 1000) & (spectral_centroid < 3000)
    vocal_centroid_score[optimal_centroid_range] = 1.0
    
    # Contrast score (vocals have high contrast)
    contrast_score = np.mean(spectral_contrast[2:5, :], axis=0)  # Mid-range contrast
    if np.max(contrast_score) > 0:
        contrast_score = contrast_score / np.max(contrast_score)
    
    # Pitch consistency (vocals have more consistent pitch)
    pitch_score = pitch_strength / (np.max(pitch_strength) + 1e-8)
    
    # Harmonic content (vocals are more harmonic)
    harmonic_score = harmonic_energy / (np.max(harmonic_energy) + 1e-8)
    
    # Combined vocal score with weights
    vocal_score = (
        vocal_freq_energy * 0.25 +
        vocal_centroid_score * 0.20 +
        contrast_score * 0.20 +
        pitch_score * 0.20 +
        harmonic_score * 0.15
    )
    
    # Smooth the score
    vocal_score = signal.medfilt(vocal_score, kernel_size=15)
    
    # Energy calculation
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    energy_threshold = np.percentile(rms, energy_percentile)
    
    # Find best vocal segments
    frames_to_time = librosa.frames_to_time(np.arange(len(vocal_score)), sr=sr, hop_length=hop_length)
    segment_frames = int(segment_duration * sr / hop_length)
    
    best_segments = []
    
    # Sliding window with overlap
    for i in range(0, len(vocal_score) - segment_frames, segment_frames // 3):
        segment_vocal_score = np.mean(vocal_score[i:i+segment_frames])
        segment_energy = np.mean(rms[i:i+segment_frames])
        segment_consistency = 1.0 - np.std(vocal_score[i:i+segment_frames])
        
        if segment_vocal_score > vocal_threshold and segment_energy > energy_threshold * 0.7:
            segment_start_time = frames_to_time[i]
            segment_quality = (
                segment_vocal_score * 0.6 + 
                (segment_energy / np.max(rms)) * 0.3 +
                segment_consistency * 0.1
            )
            
            best_segments.append({
                'start_frame': i,
                'end_frame': i + segment_frames,
                'start_time': segment_start_time,
                'end_time': segment_start_time + segment_duration,
                'quality': segment_quality,
                'vocal_score': segment_vocal_score,
                'energy': segment_energy
            })
    
    # Adaptive threshold if no segments found
    if len(best_segments) == 0:
        adaptive_threshold = np.percentile(vocal_score, 70)
        print(f"Using adaptive vocal threshold: {adaptive_threshold:.3f}")
        
        for i in range(0, len(vocal_score) - segment_frames, segment_frames // 3):
            segment_vocal_score = np.mean(vocal_score[i:i+segment_frames])
            segment_energy = np.mean(rms[i:i+segment_frames])
            
            if segment_vocal_score > adaptive_threshold:
                segment_start_time = frames_to_time[i]
                segment_quality = segment_vocal_score * 0.7 + (segment_energy / np.max(rms)) * 0.3
                
                best_segments.append({
                    'start_frame': i,
                    'end_frame': i + segment_frames,
                    'start_time': segment_start_time,
                    'end_time': segment_start_time + segment_duration,
                    'quality': segment_quality,
                    'vocal_score': segment_vocal_score,
                    'energy': segment_energy
                })
    
    # Sort by quality
    best_segments.sort(key=lambda x: x['quality'], reverse=True)
    
    # Extract and process top segments
    extracted_files = []
    
    for i, segment in enumerate(best_segments[:3]):
        start_sample = int(segment['start_time'] * sr)
        end_sample = min(int(segment['end_time'] * sr), len(y))
        
        # Extract segment
        segment_audio = y[start_sample:end_sample]
        
        # Separate vocals from this segment
        print(f"Separating vocals for segment {i+1}...")
        vocals, instrumental = advanced_vocal_separation(segment_audio, sr, method='spectral_masking')
        
        # Enhance vocal quality
        vocals = enhance_vocal_quality(vocals, sr)
        
        # Apply dynamic volume effects
        vocals = apply_dynamic_volume(vocals, sr, effect_type=volume_effect, intensity=0.7)
        
        # Save processed vocals
        output_path = os.path.join(output_dir, f"{base_name}_enhanced_vocal_{i+1}.wav")
        sf.write(output_path, vocals, sr)
        
        # Also save the separated instrumental
        instrumental_path = os.path.join(output_dir, f"{base_name}_instrumental_{i+1}.wav")
        sf.write(instrumental_path, instrumental, sr)
        
        extracted_files.append({
            'vocal_path': output_path,
            'instrumental_path': instrumental_path,
            'start_time': segment['start_time'],
            'end_time': segment['end_time'],
            'quality_score': segment['quality'],
            'vocal_score': segment['vocal_score']
        })
        
        print(f"Enhanced vocal segment {i+1}: {segment['start_time']:.2f}s to {segment['end_time']:.2f}s")
        print(f"  Quality: {segment['quality']:.3f}, Vocal Score: {segment['vocal_score']:.3f}")
        print(f"  Vocal: {output_path}")
        print(f"  Instrumental: {instrumental_path}")
    
    # Generate analysis plot
    if plot_analysis:
        plt.figure(figsize=(16, 12))
        
        # Waveform
        plt.subplot(5, 1, 1)
        librosa.display.waveshow(y, sr=sr, alpha=0.6)
        plt.title('Original Waveform')
        for segment in best_segments[:3]:
            plt.axvspan(segment['start_time'], segment['end_time'], color='red', alpha=0.3)
        
        # Spectrogram
        plt.subplot(5, 1, 2)
        librosa.display.specshow(librosa.amplitude_to_db(S, ref=np.max), 
                                y_axis='log', x_axis='time', sr=sr)
        plt.title('Spectrogram')
        
        # Vocal score
        plt.subplot(5, 1, 3)
        plt.plot(frames_to_time, vocal_score, label='Enhanced Vocal Score', color='blue', linewidth=2)
        plt.axhline(y=vocal_threshold, color='r', linestyle='--', label=f'Threshold ({vocal_threshold})')
        plt.title('Enhanced Vocal Detection Score')
        plt.legend()
        
        # Energy and pitch
        plt.subplot(5, 1, 4)
        plt.plot(frames_to_time, rms / np.max(rms), label='Energy', color='orange', alpha=0.7)
        plt.plot(frames_to_time[:len(pitch_score)], pitch_score, label='Pitch Strength', color='green', alpha=0.7)
        plt.title('Energy and Pitch Analysis')
        plt.legend()
        
        # Feature comparison
        plt.subplot(5, 1, 5)
        plt.plot(frames_to_time, vocal_freq_energy, label='Vocal Freq Energy', alpha=0.7)
        plt.plot(frames_to_time, vocal_centroid_score, label='Centroid Score', alpha=0.7)
        plt.plot(frames_to_time, contrast_score, label='Contrast Score', alpha=0.7)
        plt.title('Vocal Feature Analysis')
        plt.legend()
        plt.xlabel('Time (s)')
        
        plt.tight_layout()
        plot_path = os.path.join(output_dir, f"{base_name}_enhanced_analysis.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Enhanced analysis plot saved: {plot_path}")
    
    return extracted_files

# Update the main function to include the new enhanced extraction
def main():
    parser = argparse.ArgumentParser(description='Enhanced audio processing with dynamic effects.')
    parser.add_argument('--input', '-i', type=str, default="testa.mp3", help='Input audio file path')
    parser.add_argument('--output_dir', default="outputs", help="Directory to save extracted segments")
    parser.add_argument('--segment_duration', type=float, default=15, help="Duration of segments to extract")
    parser.add_argument('--vocal_threshold', type=float, default=0.5, help="Threshold for vocal presence (0-1)")
    parser.add_argument('--energy_percentile', type=float, default=80, help="Energy percentile threshold")
    parser.add_argument('--volume_effect', choices=['fade_in_out', 'crescendo', 'diminuendo', 'wave', 'dynamic_range'], 
                        default='dynamic_range', help='Type of volume effect to apply')
    parser.add_argument('--separation_method', choices=['spectral_masking', 'harmonic_separation', 'median_filter'], 
                        default='spectral_masking', help='Vocal separation method')
    parser.add_argument('--no_plot', action='store_false', dest='plot_analysis', help='Disable analysis plots')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Audio file '{args.input}' not found.")
        return
    
    try:
        # Run enhanced vocal extraction
        result = extract_best_vocals_enhanced(
            args.input,
            output_dir=args.output_dir,
            segment_duration=args.segment_duration,
            vocal_threshold=args.vocal_threshold,
            energy_percentile=args.energy_percentile,
            volume_effect=args.volume_effect,
            plot_analysis=args.plot_analysis
        )
        
        print(f"\nProcessing complete! Extracted {len(result)} vocal segments.")
        print(f"Files saved in: {args.output_dir}")
        
        if result:
            best_segment = result[0]
            print(f"\nBest vocal segment:")
            print(f"  Time: {best_segment['start_time']:.2f}s to {best_segment['end_time']:.2f}s")
            print(f"  Quality Score: {best_segment['quality_score']:.3f}")
            print(f"  Vocal Score: {best_segment['vocal_score']:.3f}")
            print(f"  Enhanced Vocal: {best_segment['vocal_path']}")
            print(f"  Instrumental: {best_segment['instrumental_path']}")
        
    except Exception as e:
        print(f"Processing failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()