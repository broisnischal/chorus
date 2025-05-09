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

# from spleeter.separator import Separator
# intro, verses, drops, instrumental sections
 
 
def detect_vibe(y, sr):
    """
    Detect the vibe of a song using basic audio features.
    """
    # Extract features
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    zero_crossings = librosa.feature.zero_crossing_rate(y=y)[0]
    
    # Calculate statistics
    avg_centroid = np.mean(spectral_centroids)
    avg_rolloff = np.mean(spectral_rolloff)
    avg_zero_crossings = np.mean(zero_crossings)
    
    # Determine mood based on features
    if tempo > 120 and avg_centroid > 3000:
        return "energetic"
    elif tempo < 90 and avg_centroid < 2000:
        return "calm"
    elif avg_zero_crossings > 0.1 and avg_rolloff > 0.8:
        return "happy"
    else:
        return "dark"
 
def detect_chorus(audio_path, duration=None):
    """
    Multi-technique approach to detect the chorus in a song.
    Tries multiple methods and selects the best result.
    
    Args:
        audio_path (str): Path to the audio file
        duration (float, optional): Desired duration of chorus in seconds.
        
    Returns:
        tuple: (start_time, end_time) in seconds, and the audio data and sample rate
    """
    print(f"Loading audio file: {audio_path}")
    y, sr = librosa.load(audio_path)
    print(f"Audio loaded: {len(y)/sr:.2f} seconds at {sr}Hz")
    
    print("Analyzing song structure...")
    
    # Try beat-based chorus detection (good for songs with clear beats)
    try:
        print("Method 1: Using beat-synchronous analysis...")
        start_time_1, end_time_1 = find_chorus_by_novelty(y, sr, duration=duration)
        print(f"Method 1 detected chorus: {start_time_1:.2f}s to {end_time_1:.2f}s")
    except Exception as e:
        print(f"Method 1 failed: {e}")
        start_time_1, end_time_1 = None, None
    
    # Try feature-based segmentation (better for songs with less defined structure)
    try:
        print("Method 2: Using spectral features and segmentation...")
        # Step 1: Calculate features
        # hop_length =  512
        hop_length =  512
        
        # Harmonic content
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
        
        # Timbre variations
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop_length)
        
        # Energy/loudness
        rmse = librosa.feature.rms(y=y, hop_length=hop_length)
        
        # Create a weighted feature set for better chorus detection
        combined_features = np.vstack([
            chroma,                   # Harmony (chords)
            contrast,                 # Timbre (sound quality)
            rmse / np.max(rmse) * 2   # Energy (volume) - weighted more heavily
        ])
        
        # Calculate repetition using a recurrence matrix
        R = librosa.segment.recurrence_matrix(combined_features, mode='affinity', width=3)
        
        # Enhanced segmentation
        segment_ids = librosa.segment.agglomerative(R, k=8)
        boundaries = librosa.segment.subsegment(combined_features, segment_ids, n_segments=16)
        
        # Score segments based on repetition, energy, and duration
        segment_scores = []
        for i in range(len(boundaries) - 1):
            start_frame = boundaries[i]
            end_frame = boundaries[i+1]
            seg_duration = librosa.frames_to_time(end_frame - start_frame, sr=sr, hop_length=hop_length)
            
            # Skip very short segments
            if seg_duration < 3:
                segment_scores.append(-1)
                continue
                
            # Score based on repetition
            seg_slice = slice(start_frame, end_frame)
            repetition_score = np.mean(R[seg_slice, :])
            
            # Score based on energy/loudness
            energy_score = np.mean(rmse[:, start_frame:end_frame])
            
            # Score based on ideal chorus duration
            duration_score = 1.0
            if seg_duration < 8 or seg_duration > 35:
                duration_score = 0.7
                
            # Combined score with weights
            combined_score = (repetition_score * 0.5) + (energy_score/np.max(rmse) * 0.4) + (duration_score * 0.1)
            segment_scores.append(combined_score)
        
        # Find the segment with the highest score
        if all(score == -1 for score in segment_scores):
            best_segment = np.argmax([boundaries[i+1] - boundaries[i] for i in range(len(boundaries)-1)])
        else:
            best_segment = np.argmax(segment_scores)
        
        # Convert frame indices to time
        start_time_2 = librosa.frames_to_time(boundaries[best_segment], sr=sr, hop_length=hop_length)
        end_time_2 = librosa.frames_to_time(boundaries[best_segment + 1], sr=sr, hop_length=hop_length)
        
        print(f"Method 2 detected chorus: {start_time_2:.2f}s to {end_time_2:.2f}s")
    except Exception as e:
        print(f"Method 2 failed: {e}")
        start_time_2, end_time_2 = None, None
    
    # Choose the best method based on results
    if start_time_1 is not None and start_time_2 is not None:
        # If both methods worked, choose based on energy and duration
        segment1 = y[int(start_time_1*sr):int(end_time_1*sr)]
        segment2 = y[int(start_time_2*sr):int(end_time_2*sr)]
        
        energy1 = np.mean(librosa.feature.rms(y=segment1))
        energy2 = np.mean(librosa.feature.rms(y=segment2))
        
        # Prefer method with higher energy (typical of choruses)
        if energy1 > energy2 * 1.1:  # Method 1 is significantly more energetic
            start_time, end_time = start_time_1, end_time_1
            print("Selected Method 1 results (higher energy)")
        elif energy2 > energy1 * 1.1:  # Method 2 is significantly more energetic
            start_time, end_time = start_time_2, end_time_2
            print("Selected Method 2 results (higher energy)")
        else:
            # If energies are similar, prefer method with better duration
            dur1 = end_time_1 - start_time_1
            dur2 = end_time_2 - start_time_2
            
            # Prefer duration closer to ideal chorus length (15-25 seconds)
            ideal_duration = 20 if duration is None else duration
            if abs(dur1 - ideal_duration) < abs(dur2 - ideal_duration):
                start_time, end_time = start_time_1, end_time_1
                print("Selected Method 1 results (better duration)")
            else:
                start_time, end_time = start_time_2, end_time_2
                print("Selected Method 2 results (better duration)")
    elif start_time_1 is not None:
        start_time, end_time = start_time_1, end_time_1
        print("Using Method 1 results (Method 2 failed)")
    elif start_time_2 is not None:
        start_time, end_time = start_time_2, end_time_2
        print("Using Method 2 results (Method 1 failed)")
    else:
        # Fallback to a simple approach if both methods failed
        print("Both methods failed. Using fallback method...")
        
        # Simply look for the loudest extended segment
        # hop_length = 512
        hop_length = 512
        rmse = librosa.feature.rms(y=y, hop_length=hop_length)[0]
        
        # Smooth the energy curve
        smoothed_rmse = np.convolve(rmse, np.ones(10)/10, mode='same')
        
        # Find peaks in energy
        peaks = librosa.util.peak_pick(smoothed_rmse, pre_max=20, post_max=20,
                                     pre_avg=20, post_avg=20, delta=0.1, wait=20)
        
        if len(peaks) > 0:
            # Get the highest energy peak
            peak_energies = [smoothed_rmse[p] for p in peaks]
            best_peak = peaks[np.argmax(peak_energies)]
            
            # Convert to time
            peak_time = librosa.frames_to_time(best_peak, sr=sr, hop_length=hop_length)
            
            # Set duration (default 20 seconds or requested duration)
            chorus_duration = 20.0 if duration is None else duration
            
            # Center the chorus around the peak
            start_time = max(0, peak_time - chorus_duration/2)
            end_time = min(len(y)/sr, start_time + chorus_duration)
        else:
            # Last resort: just take a section from the middle of the song
            total_duration = len(y)/sr
            chorus_duration = 20.0 if duration is None else duration
            start_time = total_duration/3  # Start around 1/3 through the song
            end_time = min(total_duration, start_time + chorus_duration)
    
    # If the user specified a duration, adjust as needed
    if duration is not None:
        detected_duration = end_time - start_time
        if duration != detected_duration:
            print(f"Adjusting to match requested duration: {duration}s")
            # If requested duration is longer
            if duration > detected_duration:
                # Try to extend equally on both sides if possible
                extra_needed = duration - detected_duration
                extend_front = min(start_time, extra_needed/2)
                extend_back = min((len(y)/sr - end_time), extra_needed - extend_front)
                
                # Apply extensions
                start_time -= extend_front
                end_time += extend_back
            else:
                # If shorter duration requested, center it on the detected chorus
                center = (start_time + end_time) / 2
                start_time = center - (duration / 2)
                end_time = center + (duration / 2)
    
    print(f"Final chorus extraction: {start_time:.2f}s to {end_time:.2f}s (duration: {end_time - start_time:.2f}s)")
    
    return start_time, end_time, y, sr
 
def detect_sections(audio_path):
    y, sr = librosa.load(audio_path)
    
    # Extract features
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    
    # Combine features (normalized)
    features = np.vstack([
        librosa.util.normalize(chroma),
        librosa.util.normalize(rms),
        librosa.util.normalize(spectral_contrast)
    ])
    
    # Segment using similarity matrix
    R = librosa.segment.recurrence_matrix(features, sym=True, mode='affinity')
    boundaries = librosa.segment.agglomerative(R, k=10)  # Detect ~10 sections
    
    # Label sections based on energy and spectral patterns
    sections = []
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i+1]
        segment = y[start:end]
        
        # Feature analysis for labeling
        energy = np.mean(rms[:, start:end])
        spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=segment))
        
        if energy < 0.2:
            label = "intro/outro"
        elif spectral_flatness > 0.7:
            label = "instrumental"
        elif energy > 0.8:
            label = "chorus/drop"
        else:
            label = "verse"
        
        sections.append({
            "start": librosa.frames_to_time(start, sr=sr),
            "end": librosa.frames_to_time(end, sr=sr),
            "label": label,
            "energy": energy
        })
    
    return sections
 
def find_chorus_by_novelty(y, sr, hop_length=512, duration=None):
    """
    Alternative method to find the chorus by looking for repeated sections with
    high energy and certain novelty characteristics typical of choruses.
    
    Args:
        y (np.ndarray): Audio time series
        sr (int): Sample rate
        hop_length (int): Hop length for feature extraction
        duration (float, optional): Desired duration in seconds
        
    Returns:
        tuple: (start_time, end_time) in seconds
    """
    # Compute novelty curve to find significant changes in the music
    print("Computing novelty curve...")
    
    # Extract mel spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop_length)
    
    # Extract beat-synchronous features for better structure detection
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    
    # Compute onset strength envelope (novelty function)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    
    # Compute beat-synchronous chroma features
    beat_chroma = librosa.util.sync(librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length),
                                  beats, aggregate=np.median)
    
    # Compute energy
    energy = librosa.feature.rms(y=y, hop_length=hop_length)
    beat_energy = librosa.util.sync(energy, beats)
    
    # Normalize features
    beat_chroma = librosa.util.normalize(beat_chroma, axis=1)
    beat_energy = librosa.util.normalize(beat_energy, axis=1)
    
    # Create weighted feature set for chorus detection
    combined_features = np.vstack([
        beat_chroma * 1.0,          # Harmonic content
        beat_energy * 2.0           # Energy (weighted more heavily)
    ])
    
    # Compute self-similarity matrix
    R = librosa.segment.recurrence_matrix(combined_features, k=5, width=3, sym=True, mode='affinity')
    
    # Enhance diagonal
    R = R * librosa.segment.path_enhance(R, 7)
    
    # Calculate repetition kernel (to find repeated sections)
    kernel_size = 8  # Look for patterns around 8 beats long
    pattern_sim = np.zeros(len(beats) - kernel_size)
    
    # Score each beat position as potential chorus start
    for i in range(len(pattern_sim)):
        # Calculate how much this segment repeats elsewhere
        block = R[i:i+kernel_size, :]
        pattern_sim[i] = np.sum(block) / kernel_size
    
    # Get energy at each beat position (choruses tend to be louder)
    beat_energy_flat = beat_energy.flatten()
    if len(beat_energy_flat) > len(pattern_sim):
        beat_energy_flat = beat_energy_flat[:len(pattern_sim)]
    elif len(beat_energy_flat) < len(pattern_sim):
        pattern_sim = pattern_sim[:len(beat_energy_flat)]
    
    # Combine repetition and energy scores
    chorus_scores = 0.6 * librosa.util.normalize(pattern_sim) + 0.4 * librosa.util.normalize(beat_energy_flat)
    
    # Find peaks in the score function
    peaks = librosa.util.peak_pick(chorus_scores, pre_max=10, post_max=10, pre_avg=10, post_avg=10, delta=0.2, wait=10)
    
    if len(peaks) == 0:
        # Fallback if no clear peaks
        best_start_beat = np.argmax(chorus_scores)
    else:
        # Get the highest scoring peak
        peak_scores = [chorus_scores[p] for p in peaks]
        best_peak = np.argmax(peak_scores)
        best_start_beat = peaks[best_peak]
    
    # Convert beats to time
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop_length)
    
    # Set chorus duration (default: 16 beats or requested duration)
    if duration is None:
        # Aim for about 16 beats for chorus (typical in pop music)
        if best_start_beat + 16 < len(beat_times):
            chorus_end_beat = best_start_beat + 16
        else:
            chorus_end_beat = len(beat_times) - 1
    else:
        # Find the beat closest to our requested duration
        chorus_end_idx = best_start_beat
        while chorus_end_idx + 1 < len(beat_times) and \
              beat_times[chorus_end_idx] - beat_times[best_start_beat] < duration:
            chorus_end_idx += 1
        chorus_end_beat = chorus_end_idx
    
    # Get start and end times
    start_time = beat_times[best_start_beat]
    end_time = beat_times[chorus_end_beat]
    
    detected_duration = end_time - start_time
    if duration is not None and detected_duration < duration:
        # If we're still short on duration, extend to requested length if possible
        end_time = min(start_time + duration, len(y)/sr)
    
    return start_time, end_time
 
 
def extract_segment(y, sr, start_time, end_time):
    """
    Extract a segment of audio between start_time and end_time.
    
    Args:
        y (np.ndarray): Audio time series
        sr (int): Sample rate
        start_time (float): Start time in seconds
        end_time (float): End time in seconds
        
    Returns:
        np.ndarray: The extracted audio segment
    """
    # Convert time to samples
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)
 
    # Extract the segment
    extracted = y[start_sample:end_sample]
    
    # Apply fade-out over last 1.5 seconds
    fade_out_len = int(sr * 1.5)
    if len(extracted) > fade_out_len:
        fade_curve = np.linspace(1.0, 0.0, fade_out_len)
        extracted[-fade_out_len:] *= fade_curve
    
    # Extract the segment
    # return y[start_sample:end_sample]
    return extracted
 
 
def save_audio_segment(audio_segment, sr, output_path):
    """
    Save audio segment to file.
    
    Args:
        audio_segment (np.ndarray): Audio segment to save
        sr (int): Sample rate
        output_path (str): Path to save the audio file
    """
    print(f"Saving extracted chorus to: {output_path}")
 
 
    sf.write(output_path, audio_segment, sr)
    print(f"Saved {len(audio_segment)/sr:.2f} seconds of audio")
 
# highlight reel
# def create_highlight_reel(y, sr, sections):
#     highlights = []
#     tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
#     beat_times = librosa.frames_to_time(beats, sr=sr)
    
#     for section in sections:
#         if section["label"] in ["chorus/drop", "instrumental"]:
#             start_idx = np.searchsorted(beat_times, section["start"])
#             end_idx = np.searchsorted(beat_times, section["end"])
            
#             # Ensure we start/end on a beat
#             start_beat = beat_times[max(0, start_idx - 1)]
#             end_beat = beat_times[min(len(beat_times) - 1, end_idx + 1)]
            
#             segment = y[int(start_beat * sr):int(end_beat * sr)]
#             highlights.append(segment)
    
#     return np.concatenate(highlights)
 
 
def detect_impactful_moment(y, sr):
    # Onset detection (sudden changes)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
    
    # Find the loudest onset
    rms = librosa.feature.rms(y=y)
    max_energy = 0
    impact_time = 0
    
    for frame in onset_frames:
        frame_energy = rms[0, frame]
        if frame_energy > max_energy:
            max_energy = frame_energy
            impact_time = librosa.frames_to_time(frame, sr=sr)
    
    return impact_time
 



def extract_best_vocals_and_highlights(input_file, output_dir="outputs", segment_duration=10, 
                                      vocal_threshold=0.6, energy_percentile=85, 
                                      plot_analysis=True):
    """
    Extract the best vocal segments and main highlights from an audio file.
    
    Parameters:
    - input_file: Path to input audio file
    - output_dir: Directory to save extracted segments
    - segment_duration: Duration of segments to extract (in seconds)
    - vocal_threshold: Threshold for vocal presence score (0-1)
    - energy_percentile: Percentile for energy threshold (0-100)
    - plot_analysis: Whether to generate analysis plots
    
    Returns:
    - Dictionary containing paths to extracted segments and analysis data
    """
    print(f"Processing file: {input_file}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load audio file
    y, sr = librosa.load(input_file, sr=None)
    print(f"Audio loaded: {len(y)/sr:.2f} seconds at {sr}Hz")
    
    # Get file name without extension for output files
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    
    # Extract features
    # 1. Compute spectrogram
    S = np.abs(librosa.stft(y))
    
    # 2. Compute mel-spectrogram
    mel_spec = librosa.feature.melspectrogram(S=S, sr=sr)
    
    # 3. Extract harmonic and percussive components
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    
    # 4. Compute RMS energy
    hop_length = 512
    frame_length = 2048
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    
    # 5. Compute spectral contrast for vocal detection
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    
    # 6. Compute chroma features
    chroma = librosa.feature.chroma_stft(S=S, sr=sr)
    
    # 7. Onsets for rhythmic analysis
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    
    # Calculate vocal presence score
    # Higher mid-frequency energy and spectral contrast often indicate vocals
    vocal_band_energy = np.mean(mel_spec[15:35, :], axis=0)  # Mid-frequency bands where vocals typically reside
    if np.max(vocal_band_energy) > 0:  # Prevent division by zero
        vocal_band_energy = vocal_band_energy / np.max(vocal_band_energy)
    else:
        vocal_band_energy = np.zeros_like(vocal_band_energy)
    
    # Higher contrast in these bands also suggests vocals
    vocal_contrast = np.mean(contrast[1:4, :], axis=0)
    if np.max(vocal_contrast) > 0:  # Prevent division by zero
        vocal_contrast = vocal_contrast / np.max(vocal_contrast)
    else:
        vocal_contrast = np.zeros_like(vocal_contrast)
    
    # Combine into overall vocal score
    vocal_score = 0.6 * vocal_band_energy + 0.4 * vocal_contrast
    
    # Smooth the vocal score with median filtering
    vocal_score_smooth = signal.medfilt(vocal_score, kernel_size=11)
    
    # Calculate energy percentile threshold
    energy_threshold = np.percentile(rms, energy_percentile)
    
    # Convert frame indices to time
    frames_to_time = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    
    # Find segments with high vocal presence and energy
    segment_frames = int(segment_duration * sr / hop_length)
    best_segments = []
    
    for i in range(0, len(vocal_score_smooth) - segment_frames, segment_frames // 4):  # 75% overlap
        segment_vocal_score = np.mean(vocal_score_smooth[i:i+segment_frames])
        segment_energy = np.mean(rms[i:i+segment_frames])
        
        if segment_vocal_score > vocal_threshold and segment_energy > energy_threshold * 0.8:
            segment_start_time = frames_to_time[i]
            segment_quality = segment_vocal_score * 0.7 + (segment_energy / np.max(rms)) * 0.3
            best_segments.append({
                'start_frame': i,
                'end_frame': i + segment_frames,
                'start_time': segment_start_time,
                'end_time': segment_start_time + segment_duration,
                'quality': segment_quality,
                'type': 'vocal'
            })
    
    # If no segments found with the threshold, adaptively lower the threshold
    if len(best_segments) == 0:
        print("No segments found with initial threshold. Trying adaptive threshold...")
        # Calculate the 75th percentile of vocal scores as new threshold
        adaptive_threshold = np.percentile(vocal_score_smooth, 75) * 0.9
        print(f"New adaptive threshold: {adaptive_threshold:.3f}")
        
        for i in range(0, len(vocal_score_smooth) - segment_frames, segment_frames // 4):
            segment_vocal_score = np.mean(vocal_score_smooth[i:i+segment_frames])
            segment_energy = np.mean(rms[i:i+segment_frames])
            
            if segment_vocal_score > adaptive_threshold and segment_energy > energy_threshold * 0.7:
                segment_start_time = frames_to_time[i]
                segment_quality = segment_vocal_score * 0.7 + (segment_energy / np.max(rms)) * 0.3
                best_segments.append({
                    'start_frame': i,
                    'end_frame': i + segment_frames,
                    'start_time': segment_start_time,
                    'end_time': segment_start_time + segment_duration,
                    'quality': segment_quality,
                    'type': 'vocal'
                })
    
    # If still no segments found, just take the highest scoring segments
    if len(best_segments) == 0:
        print("Still no segments found. Selecting best available segments...")
        # Create segments with overlapping windows
        all_segments = []
        for i in range(0, len(vocal_score_smooth) - segment_frames, segment_frames // 4):
            segment_vocal_score = np.mean(vocal_score_smooth[i:i+segment_frames])
            segment_energy = np.mean(rms[i:i+segment_frames])
            segment_start_time = frames_to_time[i]
            segment_quality = segment_vocal_score * 0.7 + (segment_energy / np.max(rms)) * 0.3
            all_segments.append({
                'start_frame': i,
                'end_frame': i + segment_frames,
                'start_time': segment_start_time,
                'end_time': segment_start_time + segment_duration,
                'quality': segment_quality,
                'type': 'vocal'
            })
        
        # Sort by quality and take top 3
        all_segments.sort(key=lambda x: x['quality'], reverse=True)
        best_segments = all_segments[:3]
    # Find main highlight (climax) segments based on energy and structure
    # Look for sections with high energy that also have significant change in spectral content
    spectral_flux = librosa.onset.onset_strength(S=S, sr=sr)
    flux_smoothed = signal.medfilt(spectral_flux, kernel_size=11)
    
    highlight_segments = []
    for i in range(0, len(flux_smoothed) - segment_frames, segment_frames // 4):
        segment_flux = np.mean(flux_smoothed[i:i+segment_frames])
        segment_energy = np.mean(rms[i:i+segment_frames])
        
        # Calculate dynamic range within segment
        if len(rms[i:i+segment_frames]) > 0:
            dynamic_range = np.max(rms[i:i+segment_frames]) / (np.mean(rms[i:i+segment_frames]) + 1e-5)
        else:
            dynamic_range = 0
            
        highlight_score = (segment_energy / np.max(rms)) * 0.5 + segment_flux * 0.3 + (dynamic_range / 10) * 0.2
        
        if segment_energy > energy_threshold:
            segment_start_time = frames_to_time[i]
            highlight_segments.append({
                'start_frame': i,
                'end_frame': i + segment_frames,
                'start_time': segment_start_time,
                'end_time': segment_start_time + segment_duration,
                'quality': highlight_score,
                'type': 'highlight'
            })
    
    # Sort segments by quality score
    best_segments.sort(key=lambda x: x['quality'], reverse=True)
    highlight_segments.sort(key=lambda x: x['quality'], reverse=True)
    
    # Extract top segments
    extracted_files = {'vocals': [], 'highlights': []}
    
    # Extract top 3 vocal segments or fewer if less available
    for i, segment in enumerate(best_segments[:3]):
        if i >= len(best_segments):
            break
            
        start_sample = int(segment['start_time'] * sr)
        end_sample = min(int(segment['end_time'] * sr), len(y))
        
        segment_audio = y[start_sample:end_sample]
        output_path = os.path.join(output_dir, f"{base_name}_vocal_{i+1}.wav")
        sf.write(output_path, segment_audio, sr)
        
        extracted_files['vocals'].append({
            'path': output_path,
            'start_time': segment['start_time'],
            'end_time': segment['end_time'],
            'quality_score': segment['quality']
        })
        
        print(f"Extracted vocal segment {i+1}: {segment['start_time']:.2f}s to {segment['end_time']:.2f}s (score: {segment['quality']:.3f})")
        print(f"Saved to: {output_path}")
    
    # Extract top 2 highlight segments
    for i, segment in enumerate(highlight_segments[:2]):
        if i >= len(highlight_segments):
            break
            
        start_sample = int(segment['start_time'] * sr)
        end_sample = min(int(segment['end_time'] * sr), len(y))
        
        segment_audio = y[start_sample:end_sample]
        output_path = os.path.join(output_dir, f"{base_name}_highlight_{i+1}.wav")
        sf.write(output_path, segment_audio, sr)
        
        extracted_files['highlights'].append({
            'path': output_path,
            'start_time': segment['start_time'],
            'end_time': segment['end_time'],
            'quality_score': segment['quality']
        })
        
        print(f"Extracted highlight segment {i+1}: {segment['start_time']:.2f}s to {segment['end_time']:.2f}s (score: {segment['quality']:.3f})")
        print(f"Saved to: {output_path}")
    
    # Generate visualization if requested
    if plot_analysis:
        plt.figure(figsize=(15, 10))
        
        # Plot waveform
        plt.subplot(4, 1, 1)
        librosa.display.waveshow(y, sr=sr, alpha=0.6)
        plt.title('Waveform')
        plt.xlabel('')
        
        # Mark extracted segments on waveform
        for segment in best_segments[:3]:
            if segment['type'] == 'vocal':
                plt.axvspan(segment['start_time'], segment['end_time'], color='green', alpha=0.3)
                
        for segment in highlight_segments[:2]:
            plt.axvspan(segment['start_time'], segment['end_time'], color='red', alpha=0.2)
            
        # Plot spectrogram
        plt.subplot(4, 1, 2)
        librosa.display.specshow(librosa.amplitude_to_db(S, ref=np.max), 
                                y_axis='log', x_axis='time', sr=sr)
        plt.title('Spectrogram')
        plt.xlabel('')
        
        # Plot vocal score
        plt.subplot(4, 1, 3)
        plt.plot(frames_to_time, vocal_score_smooth, label='Vocal Score', color='blue')
        plt.axhline(y=vocal_threshold, color='r', linestyle='--', label=f'Threshold ({vocal_threshold})')
        plt.title('Vocal Presence Score')
        plt.xlabel('')
        plt.legend()
        
        # Plot energy and flux
        plt.subplot(4, 1, 4)
        plt.plot(frames_to_time, rms / np.max(rms), label='Energy', color='orange')
        plt.plot(frames_to_time[:len(flux_smoothed)], flux_smoothed / np.max(flux_smoothed), 
                label='Spectral Flux', color='purple', alpha=0.7)
        plt.axhline(y=energy_threshold / np.max(rms), color='r', linestyle='--', 
                   label=f'Energy Threshold (p{energy_percentile})')
        plt.title('Energy and Spectral Flux')
        plt.legend()
        
        plt.tight_layout()
        analysis_plot_path = os.path.join(output_dir, f"{base_name}_analysis.png")
        plt.savefig(analysis_plot_path)
        plt.close()
        
        print(f"Analysis plot saved to: {analysis_plot_path}")
        extracted_files['analysis_plot'] = analysis_plot_path
    
    return extracted_files

# def plot_waveform(y, sr, sections):
#     plt.figure(figsize=(15, 5))
#     librosa.display.waveshow(y, sr=sr, alpha=0.5)
    
#     for section in sections:
#         plt.axvspan(section["start"], section["end"],
#                    color=label_colors[section["label"]],
#                    alpha=0.3)
#         plt.text((section["start"] + section["end"]) / 2, 0.8,
#                 section["label"], ha='center', fontsize=10)
    
#     plt.title("Song Structure Analysis")
#     plt.show()
 
# def detect_best_vocal_segment(audio_path, duration=20.0):
#     """
#     Detects the segment with the strongest vocals using Spleeter.
#     Args:
#         audio_path (str): Path to the audio file.
#         duration (float): Duration of the segment to extract (in seconds).
#     Returns:
#         (start_time, end_time): Start and end time (in seconds) of the best vocal segment.
#     """
#     # Separate vocals using Spleeter
#     separator = Separator('spleeter:2stems')
#     prediction = separator.separate_to_file(audio_path, './spleeter_output')
#     # Find the separated file
#     import glob
#     import soundfile as sf
#     import numpy as np
#     import os

#     # Spleeter outputs to ./spleeter_output/{filename}/vocals.wav
#     base = os.path.splitext(os.path.basename(audio_path))[0]
#     vocal_path = f'./spleeter_output/{base}/vocals.wav'
#     if not os.path.exists(vocal_path):
#         raise FileNotFoundError(f"Vocal file not found: {vocal_path}")

#     y_vocals, sr = sf.read(vocal_path)
#     # If stereo, take mean
#     if len(y_vocals.shape) > 1:
#         y_vocals = np.mean(y_vocals, axis=1)

#     # Compute energy envelope
#     frame_length = int(sr * 0.5)  # 0.5 second frames
#     hop_length = int(sr * 0.25)   # 0.25 second hops
#     energies = [
#         np.sum(np.abs(y_vocals[i:i+frame_length]))
#         for i in range(0, len(y_vocals) - frame_length, hop_length)
#     ]
#     energies = np.array(energies)
#     # Find the window with the highest energy sum over the desired duration
#     window_size = int((duration / 0.25) - 1)
#     if window_size >= len(energies):
#         start_idx = 0
#     else:
#         summed = np.convolve(energies, np.ones(window_size), 'valid')
#         start_idx = np.argmax(summed)
#     start_time = start_idx * 0.25
#     end_time = start_time + duration
#     return start_time, end_time


## feature update

def separate_vocals(input_path, output_dir="outputs", model_name="yamnet"):
    """
    Separate vocals from instrumental in an audio file.
    
    Args:
        input_path (str): Path to input audio file
        output_dir (str): Directory to save output files
        model_name (str): Name of the model to use for separation
        
    Returns:
        dict: Paths to the generated output files
    """
    print(f"Processing: {input_path}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get filename for output files
    filename = os.path.splitext(os.path.basename(input_path))[0]
    
    # Load audio file
    y, sr = librosa.load(input_path, sr=None)
    
    # Run separation based on selected method
    if model_name == "yamnet":
        vocals, instrumental = separate_with_yamnet(y, sr)
    else:
        vocals, instrumental = separate_with_filter(y, sr)
    
    # Define output paths
    vocals_path = os.path.join(output_dir, f"{filename}_vocals.wav")
    instrumental_path = os.path.join(output_dir, f"{filename}_instrumental.wav")
    
    # Save output files
    sf.write(vocals_path, vocals, sr)
    sf.write(instrumental_path, instrumental, sr)
    
    print(f"Vocal track saved to: {vocals_path}")
    print(f"Instrumental track saved to: {instrumental_path}")
    
    return {
        "vocals": vocals_path,
        "instrumental": instrumental_path
    }

# def separate_with_filter(y, sr):
#     """
#     Simple vocal separation using frequency filtering.
#     This is a basic method that assumes vocals are primarily in mid-range frequencies.
    
#     Args:
#         y (np.ndarray): Audio signal
#         sr (int): Sample rate
        
#     Returns:
#         tuple: (vocals, instrumental)
#     """
#     # Convert to mono if stereo
#     if len(y.shape) > 1:
#         y = np.mean(y, axis=1)
    
#     # Design bandpass filter for vocals (300Hz - 3400Hz)
#     # These frequencies are common for human voice
#     nyquist = sr / 2
#     low = 300 / nyquist
#     high = 3400 / nyquist
#     b, a = signal.butter(4, [low, high], btype='band')
    
#     # Apply filter to get vocals
#     vocals = signal.filtfilt(b, a, y)
    
#     # Get instrumental by subtracting vocals from original
#     instrumental = y - vocals
    
#     return vocals, instrumental

# def separate_with_yamnet(y, sr):
#     """
#     Vocal separation using YAMNet model for audio classification.
#     This method uses spectral masking to separate vocals from instrumental.
    
#     Args:
#         y (np.ndarray): Audio signal
#         sr (int): Sample rate
        
#     Returns:
#         tuple: (vocals, instrumental)
#     """
#     # Ensure mono
#     if len(y.shape) > 1:
#         y = np.mean(y, axis=1)
    
#     # Resample to 16kHz for YAMNet
#     if sr != 16000:
#         y = librosa.resample(y, orig_sr=sr, target_sr=16000)
#         sr = 16000
    
#     # Load YAMNet model
#     yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')
    
#     # Compute spectrogram using STFT
#     S = librosa.stft(y)
#     mag, phase = librosa.magphase(S)
    
#     # Process audio with YAMNet
#     scores, embeddings, spectrogram = yamnet_model(y)
    
#     # Get vocal probability for each frame
#     # YAMNet class 2 is "Speech", class 3 is "Human voice"
#     # We'll use these as indicators of vocal presence
#     speech_probs = scores[:, 2].numpy()
#     voice_probs = scores[:, 3].numpy()
    
#     # Combine probabilities and upsample to match spectrogram size
#     vocal_probs = np.maximum(speech_probs, voice_probs)
    
#     # Create time-frequency mask
#     mask = np.zeros_like(mag)
    
#     # Extend vocal probabilities to match spectrogram frames
#     ratio = mag.shape[1] / len(vocal_probs)
#     extended_probs = np.repeat(vocal_probs, int(ratio))[:mag.shape[1]]
    
#     # Apply the mask (extended across frequency bins)
#     for i in range(mag.shape[1]):
#         mask[:, i] = extended_probs[i]
    
#     # Apply soft mask to get vocals and instrumental
#     vocals_mag = mag * mask
#     instrumental_mag = mag * (1 - mask)
    
#     # Reconstruct audio from magnitude and phase
#     vocals_spec = vocals_mag * phase
#     instrumental_spec = instrumental_mag * phase
    
#     vocals = librosa.istft(vocals_spec)
#     instrumental = librosa.istft(instrumental_spec)
    
#     return vocals, instrumental


def separate_with_filter(y, sr, improved=True):
    """
    Enhanced vocal separation using frequency filtering and harmonic-percussive separation.
    
    Args:
        y (np.ndarray): Audio signal
        sr (int): Sample rate
        improved (bool): Whether to use improved filtering technique
        
    Returns: 
        tuple: (vocals, instrumental)
    """
    # Convert to mono if stereo
    if len(y.shape) > 1:
        y = np.mean(y, axis=1)
    
    if improved:
        # Improved method using harmonic-percussive separation first
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        
        # Design bandpass filter for vocals (80Hz - 4000Hz)
        nyquist = sr / 2
        low = 80 / nyquist
        high = 4000 / nyquist
        b, a = signal.butter(6, [low, high], btype='band')
        
        # Apply filter to harmonic component (where vocals mostly reside)
        vocals_harmonic = signal.filtfilt(b, a, y_harmonic)
        
        # Get instrumental by subtracting vocals from original
        instrumental = y - vocals_harmonic
        
        # Additional processing to clean up vocals
        vocals = post_process_vocals(vocals_harmonic, sr)
        
        return vocals, instrumental
    else:
        # Original simple filter approach
        nyquist = sr / 2
        low = 300 / nyquist
        high = 3400 / nyquist
        b, a = signal.butter(4, [low, high], btype='band')
        vocals = signal.filtfilt(b, a, y)
        instrumental = y - vocals
        return vocals, instrumental

def separate_with_yamnet(y, sr, threshold=0.3):
    """
    Enhanced vocal separation using YAMNet with better spectral masking.
    
    Args:
        y (np.ndarray): Audio signal
        sr (int): Sample rate
        threshold (float): Vocal probability threshold (0-1)
        
    Returns:
        tuple: (vocals, instrumental)
    """
    # Ensure mono
    if len(y.shape) > 1:
        y = np.mean(y, axis=1)
    
    # Resample to 16kHz for YAMNet if needed
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        sr = 16000
    
    # Load YAMNet model
    yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')
    
    # Compute mel spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=8000)
    mag = librosa.amplitude_to_db(S, ref=np.max)
    
    # Process audio with YAMNet
    scores, embeddings, spectrogram = yamnet_model(y)
    
    # Get combined vocal probability (Speech + Human voice)
    vocal_probs = np.maximum(scores[:, 2].numpy(), scores[:, 3].numpy())
    
    # Create time-frequency mask
    mask = np.zeros_like(mag)
    
    # Upsample vocal probabilities to match spectrogram frames
    ratio = mag.shape[1] / len(vocal_probs)
    extended_probs = np.repeat(vocal_probs, int(np.ceil(ratio))[:mag.shape[1]])
    
    # Apply threshold and create mask
    vocal_mask = (extended_probs > threshold).astype(float)
    
    # Smooth the mask across time
    vocal_mask = np.apply_along_axis(
        lambda x: np.convolve(x, np.ones(5)/5, mode='same'),
        axis=0,
        arr=vocal_mask
    )
    
    # Expand mask to all frequency bins
    mask = np.tile(vocal_mask, (mag.shape[0], 1))
    
    # Apply the mask
    vocals_mag = mag * mask
    instrumental_mag = mag * (1 - mask)
    
    # Convert back to linear scale
    vocals_mag = librosa.db_to_amplitude(vocals_mag)
    instrumental_mag = librosa.db_to_amplitude(instrumental_mag)
    
    # Reconstruct audio using Griffin-Lim algorithm
    vocals = librosa.feature.inverse.mel_to_audio(
        vocals_mag, sr=sr, n_iter=32)
    instrumental = librosa.feature.inverse.mel_to_audio(
        instrumental_mag, sr=sr, n_iter=32)
    
    # Match lengths
    min_len = min(len(y), len(vocals), len(instrumental))
    vocals = vocals[:min_len]
    instrumental = instrumental[:min_len]
    
    return vocals, instrumental


def post_process_vocals(vocals, sr):
    """Clean up separated vocals with additional processing"""
    # Apply noise reduction
    vocals = reduce_noise(vocals, sr)
    
    # Normalize volume
    vocals = normalize_audio(vocals)
    
    return vocals

def reduce_noise(y, sr, n_fft=2048, stationary=False):
    """Basic noise reduction using spectral gating"""
    # Compute STFT
    D = librosa.stft(y, n_fft=n_fft)
    mag, phase = librosa.magphase(D)
    
    # Estimate noise profile from first 100ms
    noise_profile = mag[:, :int(0.1 * sr / (n_fft // 2 + 1))].mean(axis=1)
    
    # Apply spectral gating
    mask = mag > (noise_profile[:, np.newaxis] * 1.5)
    clean_mag = mag * mask
    
    # Reconstruct audio
    clean_D = clean_mag * phase
    y_clean = librosa.istft(clean_D)
    
    return y_clean

def normalize_audio(y, target_dBFS=-20):
    """Normalize audio to target dBFS level"""
    rms = np.sqrt(np.mean(y**2))
    scalar = 10**(target_dBFS / 20) / (rms + 1e-6)
    y_normalized = y * scalar
    return np.clip(y_normalized, -1, 1)

def main():
    # Set up command line arguments
    parser = argparse.ArgumentParser(description='Extract chorus from audio file.')
    parser.add_argument('--input', '-i', type=str, default="testa.mp3",
                        help='Input audio file path')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output audio file path. If not specified, uses input_chorus.ext')
    parser.add_argument('--duration', '-d', type=float, default=None,
                        help='Desired duration of chorus in seconds')
    parser.add_argument('--analysis', '-a', choices=['sections', 'highlights', 'impact', 'vocal', 'vibe', 'all', 'best_vocals'],
                        default='all', help='Type of analysis to perform')
    parser.add_argument('--model', '-m', choices=['vggish', 'vibe'], default='vibe', help='Model to use for analysis')
    parser.add_argument('--output_dir', default="outputs", help="Directory to save extracted segments")
    parser.add_argument('--vocal_threshold', type=float, default=0.65, help="Threshold for vocal presence (0-1)")
    parser.add_argument('--energy_percentile', type=float, default=90, help="Percentile for energy threshold (0-100)")
    parser.add_argument('--no_plot', action="store_false", dest="plot_analysis", help="Disable analysis plots")

    parser.add_argument('--separate', '-s', choices=['yamnet', 'filter'], default='yamnet',
                        help='Model to use for separation')
    # Add the missing arguments
    parser.add_argument('--separate_vocals', action='store_true',
                        help='Perform vocal separation on the output')
    parser.add_argument('--separation_model', type=str, default='filter',
                        help='Model to use for vocal separation')


    args = parser.parse_args()
    
    # Input audio file
    audio_path = args.input
    
    # Check if file exists
    if not os.path.exists(audio_path):
        print(f"Error: Audio file '{audio_path}' not found.")
        return
    
    # Define output path
    if args.output:
        output_path = args.output
    else:
        filename, extension = os.path.splitext(audio_path)
        output_path = f"{filename}_chorus{extension}"
    
    # Load the audio file
    y, sr = librosa.load(audio_path)
    
    # if args.analysis in ['sections', 'all']:
    #     sections = detect_sections(audio_path)
    #     plot_waveform(y, sr, sections)
    
    # if args.analysis in ['highlights', 'all']:
    #     sections = detect_sections(audio_path)  # Need sections for highlights
    #     highlight_reel = create_highlight_reel(y, sr, sections)
    #     highlight_output = f"{os.path.splitext(audio_path)[0]}_highlights{os.path.splitext(audio_path)[1]}"
    #     save_audio_segment(highlight_reel, sr, highlight_output)
    
    if args.analysis in ['impact', 'all']:
        impact_time = detect_impactful_moment(y, sr)
        print(f"Most impactful moment occurs at {impact_time:.2f} seconds")
    
    # if args.analysis in ['vocal', 'all']:
    #     try:
    #         best_vocal_start, best_vocal_end = detect_best_vocal_segment(audio_path, duration=args.duration or 20.0)
    #         print(f"Best vocal segment: {best_vocal_start:.2f}s to {best_vocal_end:.2f}s")
    #         vocal_segment = extract_segment(y, sr, best_vocal_start, best_vocal_end)
    #         vocal_output = f"{os.path.splitext(audio_path)[0]}_vocal{os.path.splitext(audio_path)[1]}"
    #         save_audio_segment(vocal_segment, sr, vocal_output)
    #     except Exception as e:
    #         print(f"Vocal detection failed: {e}")

    if args.analysis in ['vibe', 'all']:
        try:
            mood = detect_vibe(y, sr)
            print(f"Detected mood of the song: {mood}")
        except Exception as e:
            print(f"Vibe detection failed: {e}")
    
    # Add new analysis type for best vocals and highlights extraction
    if args.analysis in ['best_vocals', 'all']:
        try:
            segment_duration = args.duration or 10.0
            result = extract_best_vocals_and_highlights(
                audio_path,
                output_dir=args.output_dir,
                segment_duration=segment_duration,
                vocal_threshold=args.vocal_threshold,
                energy_percentile=args.energy_percentile,
                plot_analysis=args.plot_analysis
            )
            
            print("\nVocal and highlight extraction complete!")
            
            # Check if we got any vocal segments
            if result['vocals']:
                print(f"Vocal segments extracted: {len(result['vocals'])}")
                for i, vocal in enumerate(result['vocals']):
                    print(f"  Vocal {i+1}: {vocal['start_time']:.2f}s to {vocal['end_time']:.2f}s (score: {vocal['quality_score']:.3f})")
                    print(f"    File: {vocal['path']}")
            else:
                print("No vocal segments found. Try adjusting the vocal_threshold parameter.")
                
            # Check if we got any highlight segments
            if result['highlights']:
                print(f"Highlight segments extracted: {len(result['highlights'])}")
                for i, highlight in enumerate(result['highlights']):
                    print(f"  Highlight {i+1}: {highlight['start_time']:.2f}s to {highlight['end_time']:.2f}s (score: {highlight['quality_score']:.3f})")
                    print(f"    File: {highlight['path']}")
            else:
                print("No highlight segments found. Try adjusting the energy_percentile parameter.")
            
            # If we have vocal segments and in best_vocals mode, copy the best one to main output
            if result['vocals'] and args.analysis == 'best_vocals':
                best_vocal = result['vocals'][0]
                best_vocal_path = best_vocal['path']
                print(f"\nBest vocal segment: {best_vocal['start_time']:.2f}s to {best_vocal['end_time']:.2f}s")
                print(f"Copying best vocal segment to: {output_path}")
                # Copy the best vocal segment to the main output path
                import shutil
                shutil.copy2(best_vocal_path, output_path)
                print(f"Best vocal segment saved to: {output_path}")
                
        except Exception as e:
            print(f"Best vocals extraction failed: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # Detect chorus with optional duration if not in best_vocals mode
    # uncomment later
    if args.analysis != 'best_vocals':
        chorus_start, chorus_end, y, sr = detect_chorus(audio_path, args.duration)
        
        # Extract chorus segment
        chorus_segment = extract_segment(y, sr, chorus_start, chorus_end)
        
        # Save chorus segment
        save_audio_segment(chorus_segment, sr, output_path)
        
        print(f"Successfully extracted chorus from {chorus_start:.2f}s to {chorus_end:.2f}s")
        print(f"Duration: {chorus_end - chorus_start:.2f}s")
        print(f"Chorus saved to {output_path}")
 
    # if args.separate_vocals:
    #     # Make sure we have an output file to separate
    #     if not os.path.exists(output_path):
    #         print("No output file available for vocal separation")
    #     else:
    #         try:
    #             separate_vocals(output_path, output_dir=args.output_dir, model_name=args.separation_model)
    #             print("Vocal separation completed successfully")
    #         except Exception as e:
    #             print(f"Vocal separation failed: {str(e)}")

    print("Analysis complete!")


if __name__ == "__main__":
    main()