from flask import Flask, request, jsonify, send_file
import pytube
import os
import tempfile
from main import detect_chorus, detect_vibe, detect_impactful_moment, detect_sections, detect_best_vocal_segment
import librosa
import soundfile as sf

app = Flask(__name__)

def download_youtube_audio(url):
    """
    Download audio from YouTube URL and return the file path
    """
    try:
        # Create a temporary directory
        temp_dir = tempfile.mkdtemp()
        
        # Download the video
        yt = pytube.YouTube(url)
        video = yt.streams.filter(only_audio=True).first()
        
        # Download to temporary directory
        out_file = video.download(output_path=temp_dir)
        
        # Convert to mp3
        base, ext = os.path.splitext(out_file)
        new_file = base + '.mp3'
        os.rename(out_file, new_file)
        
        return new_file
    except Exception as e:
        raise Exception(f"Error downloading YouTube video: {str(e)}")

@app.route('/analyze', methods=['POST'])
def analyze_audio():
    try:
        # Get data from request
        data = request.get_json()
        youtube_url = data.get('youtube_url')
        category = data.get('category', 'all')  # Default to 'all' if not specified
        duration = data.get('duration')  # Optional duration parameter
        
        if not youtube_url:
            return jsonify({'error': 'YouTube URL is required'}), 400
        
        # Download the audio
        audio_path = download_youtube_audio(youtube_url)
        
        # Load the audio file
        y, sr = librosa.load(audio_path)
        
        # Initialize response dictionary
        response = {
            'youtube_url': youtube_url,
            'category': category,
            'analysis': {}
        }
        
        # Perform requested analysis
        if category in ['sections', 'all']:
            sections = detect_sections(audio_path)
            response['analysis']['sections'] = sections
        
        if category in ['vibe', 'all']:
            try:
                mood = detect_vibe(y, sr)
                response['analysis']['mood'] = mood
            except Exception as e:
                response['analysis']['mood'] = f"Error: {str(e)}"
        
        if category in ['impact', 'all']:
            impact_time = detect_impactful_moment(y, sr)
            response['analysis']['impactful_moment'] = impact_time
        
        if category in ['vocal', 'all']:
            try:
                vocal_start, vocal_end = detect_best_vocal_segment(audio_path, duration)
                response['analysis']['best_vocal'] = {
                    'start': vocal_start,
                    'end': vocal_end
                }
            except Exception as e:
                response['analysis']['best_vocal'] = f"Error: {str(e)}"
        
        if category in ['chorus', 'all']:
            chorus_start, chorus_end, _, _ = detect_chorus(audio_path, duration)
            response['analysis']['chorus'] = {
                'start': chorus_start,
                'end': chorus_end
            }
        
        # Clean up temporary file
        os.remove(audio_path)
        os.rmdir(os.path.dirname(audio_path))
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download', methods=['POST'])
def download_segment():
    try:
        data = request.get_json()
        youtube_url = data.get('youtube_url')
        segment_type = data.get('segment_type')  # 'chorus', 'vocal', etc.
        duration = data.get('duration')
        
        if not youtube_url or not segment_type:
            return jsonify({'error': 'YouTube URL and segment type are required'}), 400
        
        # Download the audio
        audio_path = download_youtube_audio(youtube_url)
        
        # Load the audio
        y, sr = librosa.load(audio_path)
        
        # Get segment times based on type
        if segment_type == 'chorus':
            start_time, end_time, _, _ = detect_chorus(audio_path, duration)
        elif segment_type == 'vocal':
            start_time, end_time = detect_best_vocal_segment(audio_path, duration)
        else:
            return jsonify({'error': 'Invalid segment type'}), 400
        
        # Extract segment
        segment = y[int(start_time * sr):int(end_time * sr)]
        
        # Save segment to temporary file
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, f'{segment_type}.mp3')
        sf.write(output_path, segment, sr)
        
        # Clean up original audio
        os.remove(audio_path)
        os.rmdir(os.path.dirname(audio_path))
        
        # Send file
        return send_file(
            output_path,
            mimetype='audio/mpeg',
            as_attachment=True,
            download_name=f'{segment_type}.mp3'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
