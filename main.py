import librosa
import soundfile as sf
import numpy as np
import os
import argparse
import tensorflow as tf
from tensorflow_hub import KerasLayer
import matplotlib.pyplot as plt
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
        hop_length =  1024
        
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
        hop_length = 1024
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
 
def main():
    # Set up command line arguments
    parser = argparse.ArgumentParser(description='Extract chorus from audio file.')
    parser.add_argument('--input', '-i', type=str, default="testa.mp3",
                        help='Input audio file path')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output audio file path. If not specified, uses input_chorus.ext')
    parser.add_argument('--duration', '-d', type=float, default=None,
                        help='Desired duration of chorus in seconds')
    parser.add_argument('--analysis', '-a', choices=['sections', 'highlights', 'impact', 'vocal', 'vibe', 'all'],
                        default='all', help='Type of analysis to perform')
    parser.add_argument('--model', '-m', choices=['vggish', 'vibe'], default='vibe', help='Model to use for analysis')
                        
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
    
    # Detect chorus with optional duration
    chorus_start, chorus_end, y, sr = detect_chorus(audio_path, args.duration)
    
    # Extract chorus segment
    chorus_segment = extract_segment(y, sr, chorus_start, chorus_end)
 
    # if args.mode == "sections":
    #     sections = detect_sections(args.input)
    #     plot_waveform(y, sr, sections)
    # elif args.mode == "impact":
    #     moment = detect_impactful_moment(y, sr)
    #     print(f"Most impactful moment at {moment:.2f}s")
    # elif args.mode == "vibe":
    #     print(f"Song vibe: {detect_vibe(y, sr)}")
    
    # Save chorus segment
    save_audio_segment(chorus_segment, sr, output_path)
    
    print(f"Successfully extracted chorus from {chorus_start:.2f}s to {chorus_end:.2f}s")
    print(f"Duration: {chorus_end - chorus_start:.2f}s")
    print(f"Chorus saved to {output_path}")
 
 
if __name__ == "__main__":
    main()