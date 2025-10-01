import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import yt_dlp
from tqdm import tqdm


class VideoProcessor:
    """Handles video downloading, processing, and frame extraction."""

    def __init__(self, temp_dir: Optional[str] = None):
        self.temp_dir = Path(temp_dir) if temp_dir else Path(tempfile.gettempdir()) / "speechextract"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def download_youtube_video(self, url: str) -> str:
        """Download YouTube video and return path to downloaded file."""
        output_path = self.temp_dir / "%(title)s.%(ext)s"

        ydl_opts = {
            'format': 'best[ext=mp4]/best',
            'outtmpl': str(output_path),
            'quiet': True,
            'no_warnings': True,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Get video info first
                info = ydl.extract_info(url, download=False)
                title = info.get('title', 'video')

                # Sanitize filename
                safe_title = "".join(c for c in title if c.isalnum() or c in (' ', '-', '_')).rstrip()

                # Update output template with safe title
                ydl_opts['outtmpl'] = str(self.temp_dir / f"{safe_title}.%(ext)s")

                with yt_dlp.YoutubeDL(ydl_opts) as ydl_download:
                    ydl_download.download([url])

                # Find the downloaded file
                for ext in ['mp4', 'mkv', 'webm', 'avi']:
                    potential_path = self.temp_dir / f"{safe_title}.{ext}"
                    if potential_path.exists():
                        return str(potential_path)

                raise Exception("Could not find downloaded video file")

        except Exception as e:
            raise Exception(f"Failed to download video: {str(e)}")

    def get_video_info(self, video_path: str) -> dict:
        """Get video information using FFprobe."""
        try:
            cmd = [
                'ffprobe', '-v', 'quiet',
                '-print_format', 'json',
                '-show_format', '-show_streams',
                video_path
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            import json
            info = json.loads(result.stdout)

            # Find video stream
            video_stream = None
            for stream in info['streams']:
                if stream['codec_type'] == 'video':
                    video_stream = stream
                    break

            if not video_stream:
                raise Exception("No video stream found")

            duration = float(info['format']['duration'])
            fps = eval(video_stream['r_frame_rate'])  # e.g., "30/1" -> 30.0
            width = int(video_stream['width'])
            height = int(video_stream['height'])

            return {
                'duration': duration,
                'fps': fps,
                'width': width,
                'height': height,
                'total_frames': int(duration * fps)
            }

        except subprocess.CalledProcessError as e:
            raise Exception(f"Failed to get video info: {e}")
        except Exception as e:
            raise Exception(f"Error parsing video info: {e}")

    def extract_frames(self, video_path: str, interval: float = 1.0) -> List[Tuple[float, str]]:
        """Extract frames from video at specified interval.

        Returns:
            List of (timestamp, frame_path) tuples
        """
        video_info = self.get_video_info(video_path)
        duration = video_info['duration']

        frames_dir = self.temp_dir / "frames"
        frames_dir.mkdir(exist_ok=True)

        frames = []
        timestamps = []

        # Calculate timestamps for frame extraction
        current_time = 0.0
        while current_time < duration:
            timestamps.append(current_time)
            current_time += interval

        # Extract frames using FFmpeg
        print(f"Extracting {len(timestamps)} frames from video...")

        for i, timestamp in enumerate(tqdm(timestamps, desc="Extracting frames")):
            frame_path = frames_dir / f"frame_{i:06d}_{timestamp:.1f}s.jpg"

            cmd = [
                'ffmpeg', '-ss', str(timestamp),
                '-i', video_path,
                '-vframes', '1',
                '-q:v', '2',  # High quality
                '-y',  # Overwrite output files
                str(frame_path)
            ]

            try:
                subprocess.run(cmd, capture_output=True, check=True)
                frames.append((timestamp, str(frame_path)))
            except subprocess.CalledProcessError:
                # Skip failed frame extractions
                continue

        return frames

    def extract_video_segment(self, input_path: str, start_time: float, end_time: float, output_path: str):
        """Extract a segment from video using FFmpeg."""
        duration = end_time - start_time

        cmd = [
            'ffmpeg', '-ss', str(start_time),
            '-i', input_path,
            '-t', str(duration),
            '-c', 'copy',  # Copy streams without re-encoding for speed
            '-avoid_negative_ts', 'make_zero',
            '-y',  # Overwrite output files
            output_path
        ]

        try:
            subprocess.run(cmd, capture_output=True, check=True)
        except subprocess.CalledProcessError as e:
            raise Exception(f"Failed to extract video segment: {e}")

    def cleanup_temp_files(self):
        """Clean up temporary files."""
        try:
            import shutil
            if self.temp_dir.exists():
                shutil.rmtree(self.temp_dir)
        except Exception as e:
            print(f"Warning: Could not clean up temp files: {e}")

    def is_youtube_url(self, url: str) -> bool:
        """Check if URL is a YouTube URL."""
        youtube_domains = [
            'youtube.com', 'youtu.be', 'www.youtube.com',
            'm.youtube.com', 'music.youtube.com'
        ]
        return any(domain in url.lower() for domain in youtube_domains)

    def validate_video_file(self, file_path: str) -> bool:
        """Validate that file is a valid video file."""
        if not os.path.exists(file_path):
            return False

        # Check file extension
        valid_extensions = ['.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm']
        if not any(file_path.lower().endswith(ext) for ext in valid_extensions):
            return False

        # Try to open with OpenCV
        try:
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                return False

            # Check if we can read at least one frame
            ret, frame = cap.read()
            cap.release()
            return ret
        except Exception:
            return False