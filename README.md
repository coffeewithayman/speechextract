# SpeechExtract

Extract video segments containing a specific speaker using AI vision models.

## Features

- **Multi-platform AI Support**: Works with OpenAI GPT-4 Vision, Google Gemini Vision, and Anthropic Claude Vision
- **YouTube & Local Video Support**: Process videos from YouTube URLs or local MP4 files
- **Intelligent Segment Detection**: Finds continuous speaking segments of configurable minimum duration
- **High-Quality Extraction**: Preserves original video quality using FFmpeg
- **Progress Tracking**: Real-time progress indicators for long video processing
- **Detailed Reports**: JSON reports with detection timestamps and confidence scores

## Installation

### Prerequisites

1. **Python 3.8+**
2. **FFmpeg** - Required for video processing
   ```bash
   # Ubuntu/Debian
   sudo apt install ffmpeg

   # macOS (with Homebrew)
   brew install ffmpeg

   # Windows
   # Download from https://ffmpeg.org/download.html
   ```

### Install SpeechExtract

```bash
# Clone the repository
git clone <repository-url>
cd speechextract

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

## Configuration

1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```

2. Add your AI service API key(s) to `.env`:
   ```bash
   # Choose one or more providers
   OPENAI_API_KEY=your_openai_api_key_here
   GOOGLE_API_KEY=your_google_api_key_here
   ANTHROPIC_API_KEY=your_anthropic_api_key_here
   ```

## Usage

### Basic Usage

```bash
# Extract from local video
speechextract video.mp4 speaker.jpg

# Extract from YouTube video
speechextract "https://www.youtube.com/watch?v=xyz" speaker.jpg

# Use specific AI provider
speechextract video.mp4 speaker.jpg --provider google

# Customize detection settings
speechextract video.mp4 speaker.jpg --min-duration 10 --confidence 0.9
```

### Command Line Options

```bash
speechextract [VIDEO_SOURCE] [SPEAKER_IMAGE] [OPTIONS]

Arguments:
  VIDEO_SOURCE    YouTube URL or path to local MP4 file
  SPEAKER_IMAGE   Path to reference image of target speaker

Options:
  --provider TEXT        AI service (openai|google|anthropic) [default: openai]
  --min-duration INT     Minimum segment length in seconds [default: 15]
  --confidence FLOAT     Detection confidence threshold (0.0-1.0) [default: 0.8]
  --output-dir PATH      Custom output directory [default: current directory]
  --interval FLOAT       Frame sampling interval in seconds [default: 1.0]
  --api-key TEXT         API key for chosen provider (or set via environment)
  --help                 Show this message and exit
```

### Examples

```bash
# Extract segments of at least 30 seconds with high confidence
speechextract video.mp4 speaker.jpg --min-duration 30 --confidence 0.9

# Use Google Gemini with custom output directory
speechextract video.mp4 speaker.jpg --provider google --output-dir ./extracted

# Process YouTube video with Anthropic Claude
speechextract "https://youtu.be/abc123" speaker.jpg --provider anthropic

# Higher frame sampling rate for better detection
speechextract video.mp4 speaker.jpg --interval 0.5
```

## Output Structure

SpeechExtract creates organized output directories:

```
./output/
└── {video_name}_{speaker_name}_{timestamp}/
    ├── segment_001_00m15s.mp4     # First segment starting at 15 seconds
    ├── segment_002_03m42s.mp4     # Second segment starting at 3:42
    ├── segment_003_07m18s.mp4     # Third segment starting at 7:18
    └── detection_report.json      # Detailed analysis report
```

### Detection Report

The JSON report includes:
- Extraction settings and metadata
- Summary statistics
- Individual segment details with timestamps
- All detection points with confidence scores

## AI Provider Comparison

| Provider | Model | Strengths | API Cost |
|----------|-------|-----------|----------|
| **OpenAI** | GPT-4 Vision | High accuracy, reliable | Moderate |
| **Google** | Gemini Vision | Fast processing, good accuracy | Low |
| **Anthropic** | Claude Vision | Excellent reasoning, detailed analysis | Moderate |

## Tips for Best Results

### Speaker Image Quality
- Use clear, well-lit photos
- Face should be clearly visible
- Avoid sunglasses or heavy shadows
- Front-facing or slight angle works best

### Video Considerations
- Higher resolution videos generally give better results
- Good lighting improves detection accuracy
- Consider using `--interval 0.5` for better detection in fast-moving videos

### Performance Optimization
- Start with higher confidence (0.9) to reduce false positives
- Use longer minimum duration (20-30s) for cleaner segments
- YouTube videos are automatically downloaded in best available quality

## Troubleshooting

### Common Issues

**"FFmpeg not found"**
- Install FFmpeg using your system's package manager
- Ensure FFmpeg is in your system PATH

**"API key required"**
- Set your API key in `.env` file or pass via `--api-key`
- Verify the key is valid for your chosen provider

**"No segments found"**
- Try lowering `--confidence` threshold (e.g., 0.7)
- Reduce `--min-duration` to find shorter segments
- Check if speaker image is clear and representative

**"YouTube download failed"**
- Ensure the video is publicly accessible
- Check your internet connection
- Some videos may have download restrictions

### Getting Help

```bash
# Check dependency status
python -c "from speechextract.utils import print_dependency_status; print_dependency_status()"

# View detailed help
speechextract --help

# Check version
speechextract --version
```

## Development

### Project Structure

```
speechextract/
├── speechextract/
│   ├── __init__.py
│   ├── cli.py              # Command line interface
│   ├── core.py             # Main extraction logic
│   ├── ai_services.py      # AI vision service wrappers
│   ├── video_processor.py  # Video handling and FFmpeg operations
│   └── utils.py            # Utility functions
├── requirements.txt
├── setup.py
└── README.md
```

### Running Tests

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=speechextract
```

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Changelog

### v1.0.0
- Initial release
- Support for OpenAI, Google, and Anthropic vision models
- YouTube and local video processing
- Configurable segment detection
- Progress tracking and detailed reporting