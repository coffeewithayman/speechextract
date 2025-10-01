# SpeechExtract Tool - Implementation Plan

## Tool Overview
**Name:** `speechextract`
**Purpose:** Extract video segments containing a specific speaker using AI vision models

## CLI Interface
```bash
speechextract [VIDEO_SOURCE] [SPEAKER_IMAGE] [OPTIONS]

# Examples:
speechextract video.mp4 speaker.jpg --provider openai --min-duration 15
speechextract https://youtube.com/watch?v=xyz speaker.jpg --provider google --confidence 0.8
```

## Command Line Arguments
- `video_source`: YouTube URL or local MP4 file path
- `speaker_image`: Path to reference image of target speaker
- `--provider`: AI service (openai|google|anthropic) - default: openai
- `--min-duration`: Minimum segment length in seconds - default: 15
- `--confidence`: Detection confidence threshold - default: 0.8
- `--output-dir`: Custom output directory - default: current directory
- `--interval`: Frame sampling interval in seconds - default: 1

## Architecture & Implementation

### 1. Core Components
- **Video Processor**: Download YouTube videos (yt-dlp) or process local MP4s
- **Frame Extractor**: Use FFmpeg to extract frames at specified intervals
- **AI Vision Interface**: Unified API wrapper for OpenAI/Google/Anthropic vision models
- **Segment Detector**: Identify continuous speaker presence periods
- **Video Segmenter**: Extract and save individual MP4 segments

### 2. AI Service Integration
- **OpenAI GPT-4 Vision**: Frame analysis with face comparison prompts
- **Google Gemini Vision**: Image analysis for face detection/matching
- **Anthropic Claude Vision**: Visual comparison and speaker identification

### 3. Processing Pipeline
1. Download/validate input video
2. Extract frames every N seconds using FFmpeg
3. Send frames + reference image to chosen AI service
4. Collect detection results with timestamps and confidence scores
5. Group consecutive detections into segments (≥15 seconds)
6. Extract video segments using FFmpeg with precise timestamps
7. Save segments with naming: `{video_name}_{speaker_name}_{timestamp}.mp4`

### 4. Dependencies
- **Python 3.8+** with packages: click, requests, opencv-python, tqdm
- **FFmpeg** for video processing and extraction
- **yt-dlp** for YouTube video downloads
- **API clients**: openai, google-generativeai, anthropic

### 5. Output Structure
```
./output/
└── {video_name}_{speaker_name}_{timestamp}/
    ├── segment_001_00m15s.mp4
    ├── segment_002_03m42s.mp4
    └── detection_report.json
```

### 6. Error Handling & Features
- Progress bars for long video processing
- Robust error handling for API failures
- Configurable retry logic for API calls
- JSON output with timestamps and confidence scores
- Graceful handling of network issues and rate limits

This approach provides flexibility to switch between AI providers while maintaining consistent accuracy through vision model comparisons.