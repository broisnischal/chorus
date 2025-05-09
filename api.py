from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import tempfile
from main import detect_chorus, detect_vibe, detect_impactful_moment, detect_sections
import librosa
import soundfile as sf
import traceback
import logging
import re
import time
import yt_dlp

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # Enable CORS for all routes

# def validate_youtube_url(url):
#     """
#     Validate if the URL is a valid YouTube URL
#     """
#     youtube_regex = r'(?:youtube\.com\/(?:[^\/]+\/.+\/|(?:v|e(?:mbed)?)\/|.*[?&]v=)|youtu\.be\/)([^"&?\/\s]{11})'
#     match = re.match(youtube_regex, url)
#     if not match:
#         raise ValueError("Invalid YouTube URL format")
#     return match.group(1)

def download_youtube_audio(url, max_retries=3, retry_delay=2):
    """
    Download audio from YouTube URL using yt-dlp and return the file path
    """
    try:
        # Create a temporary directory
        temp_dir = tempfile.mkdtemp()
        logger.debug(f"Created temporary directory: {temp_dir}")
        
        # Initialize retry counter
        retries = 0
        last_error = None
        
        while retries < max_retries:
            try:
                # Set up output path
                output_path = os.path.join(temp_dir, '%(title)s.%(ext)s')
                
                # Configure yt-dlp options
                ydl_opts = {
                    'format': 'bestaudio/best',
                    'postprocessors': [{
                        'key': 'FFmpegExtractAudio',
                        'preferredcodec': 'mp3',
                        'preferredquality': '192',
                    }],
                    'outtmpl': output_path,
                }
                
                # Download the audio
                logger.debug(f"Attempting to download YouTube audio (attempt {retries + 1}/{max_retries})")
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([url])
                
                # Find the downloaded file
                downloaded_files = [f for f in os.listdir(temp_dir) if f.endswith('.mp3')]
                if not downloaded_files:
                    raise Exception("No audio file was downloaded")
                
                audio_path = os.path.join(temp_dir, downloaded_files[0])
                logger.debug(f"Successfully downloaded audio to: {audio_path}")
                return audio_path
                 
            except Exception as e:
                last_error = e
                retries += 1
                if retries < max_retries:
                    logger.warning(f"Download attempt {retries} failed: {str(e)}. Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    logger.error(f"All download attempts failed after {max_retries} retries")
                    raise Exception(f"Failed to download audio after {max_retries} attempts: {str(last_error)}")
                    
    except Exception as e:
        logger.error(f"Error in download_youtube_audio: {str(e)}")
        logger.error(traceback.format_exc())
        raise Exception(f"Error downloading YouTube audio: {str(e)}")

@app.route('/analyze', methods=['POST'])
def analyze_audio():
    try:
        # Get data from request
        data = request.get_json()
        logger.debug(f"Received request data: {data}")
        
        youtube_url = data.get('youtube_url')
        duration = data.get('duration')  # Optional duration parameter
        
        if not youtube_url:
            return jsonify({'error': 'YouTube URL is required'}), 400
        
        # Download the audio
        logger.debug("Starting audio download...")
        audio_path = download_youtube_audio(youtube_url)
        logger.debug(f"Audio downloaded to: {audio_path}")
        
        # Detect chorus
        logger.debug("Detecting chorus...")
        chorus_start, chorus_end, _, _ = detect_chorus(audio_path, duration)
        
        # Clean up temporary file
        logger.debug("Cleaning up temporary files...")
        os.remove(audio_path)
        os.rmdir(os.path.dirname(audio_path))
        
        # Convert numpy float32 to Python float for JSON serialization
        response = {
            'youtube_url': youtube_url,
            'chorus': {
                'start': float(chorus_start),
                'end': float(chorus_end)
            }
        }
        
        logger.debug("Analysis complete")
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Error in analyze_audio: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/download', methods=['POST'])
def download_segment():
    try:
        data = request.get_json()
        logger.debug(f"Received download request: {data}")
        
        youtube_url = data.get('youtube_url')
        segment_type = data.get('segment_type')  # 'chorus' only
        duration = data.get('duration')
        
        # Convert duration to float if it exists
        if duration is not None:
            duration = float(duration)
        
        if not youtube_url or not segment_type:
            return jsonify({'error': 'YouTube URL and segment type are required'}), 400
        
        if segment_type != 'chorus':
            return jsonify({'error': 'Only chorus segments are supported'}), 400
        
        # Download the audio
        logger.debug("Starting audio download...")
        audio_path = download_youtube_audio(youtube_url)
        logger.debug(f"Audio downloaded to: {audio_path}")
        
        # Load the audio
        logger.debug("Loading audio file...")
        y, sr = librosa.load(audio_path)
        
        # Get chorus segment
        logger.debug("Detecting chorus...")
        start_time, end_time, _, _ = detect_chorus(audio_path, duration)
        
        # Extract segment
        logger.debug("Extracting segment...")
        segment = y[int(start_time * sr):int(end_time * sr)]
        
        # Save segment to temporary file
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, f'{segment_type}.mp3')
        logger.debug(f"Saving segment to: {output_path}")
        sf.write(output_path, segment, sr)
        
        # Clean up original audio
        logger.debug("Cleaning up temporary files...")
        os.remove(audio_path)
        os.rmdir(os.path.dirname(audio_path))
        
        # Send file
        logger.debug("Sending file...")
        return send_file(
            output_path,
            mimetype='audio/mpeg',
            as_attachment=True,
            download_name=f'{segment_type}.mp3'
        )
    
    except Exception as e:
        logger.error(f"Error in download_segment: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=8000, host='0.0.0.0')
