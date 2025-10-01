import os
import re
from pathlib import Path
from typing import Union

from PIL import Image


def validate_video_source(source: str) -> bool:
    """Validate video source (YouTube URL or local file)."""
    # Check if it's a URL
    if is_youtube_url(source):
        return True

    # Check if it's a valid local file
    if os.path.exists(source):
        valid_extensions = ['.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm']
        return any(source.lower().endswith(ext) for ext in valid_extensions)

    return False


def validate_image_file(image_path: str) -> bool:
    """Validate image file."""
    if not os.path.exists(image_path):
        return False

    try:
        # Try to open with PIL
        with Image.open(image_path) as img:
            # Check if it's a valid image format
            valid_formats = ['JPEG', 'PNG', 'GIF', 'BMP', 'WEBP']
            return img.format in valid_formats
    except Exception:
        return False


def is_youtube_url(url: str) -> bool:
    """Check if URL is a YouTube URL."""
    youtube_patterns = [
        r'(?:https?://)?(?:www\.)?youtube\.com/watch\?v=[\w-]+',
        r'(?:https?://)?(?:www\.)?youtu\.be/[\w-]+',
        r'(?:https?://)?(?:www\.)?youtube\.com/embed/[\w-]+',
        r'(?:https?://)?(?:www\.)?youtube\.com/v/[\w-]+',
        r'(?:https?://)?(?:m\.)?youtube\.com/watch\?v=[\w-]+',
        r'(?:https?://)?(?:music\.)?youtube\.com/watch\?v=[\w-]+'
    ]

    return any(re.match(pattern, url, re.IGNORECASE) for pattern in youtube_patterns)


def sanitize_filename(filename: str) -> str:
    """Sanitize filename for cross-platform compatibility."""
    # Remove or replace invalid characters
    invalid_chars = r'[<>:"/\\|?*]'
    sanitized = re.sub(invalid_chars, '_', filename)

    # Remove leading/trailing dots and spaces
    sanitized = sanitized.strip('. ')

    # Limit length
    if len(sanitized) > 100:
        sanitized = sanitized[:100]

    return sanitized or 'untitled'


def format_duration(seconds: float) -> str:
    """Format duration in seconds to human-readable string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if it doesn't."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_size_mb(file_path: str) -> float:
    """Get file size in megabytes."""
    try:
        return os.path.getsize(file_path) / (1024 * 1024)
    except OSError:
        return 0.0


def check_dependencies() -> dict:
    """Check if required dependencies are available."""
    dependencies = {
        'ffmpeg': False,
        'ffprobe': False
    }

    # Check for ffmpeg
    try:
        import subprocess
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        dependencies['ffmpeg'] = True
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Check for ffprobe
    try:
        import subprocess
        subprocess.run(['ffprobe', '-version'], capture_output=True, check=True)
        dependencies['ffprobe'] = True
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    return dependencies


def print_dependency_status():
    """Print status of required dependencies."""
    deps = check_dependencies()

    print("🔧 Dependency Status:")
    for dep, available in deps.items():
        status = "✅ Available" if available else "❌ Missing"
        print(f"  {dep}: {status}")

    missing = [dep for dep, available in deps.items() if not available]
    if missing:
        print(f"\n⚠️  Missing dependencies: {', '.join(missing)}")
        print("Please install them before using speechextract.")
        return False

    return True