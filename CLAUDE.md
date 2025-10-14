# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SpeechExtract is a Python CLI tool that extracts video segments containing a specific speaker using AI vision models. It supports three AI providers (OpenAI GPT-4 Vision, Google Gemini Vision, and Anthropic Claude Vision) for face comparison and works with both YouTube URLs and local video files.

## Architecture

### Core Components

- **core.py** (`SpeechExtractor` class): Main orchestrator that coordinates the entire extraction pipeline:
  1. Downloads/validates video source
  2. Extracts frames at configured intervals using FFmpeg
  3. Uses AI vision services to detect speaker in each frame
  4. Groups positive detections into continuous segments
  5. Filters segments by minimum duration threshold
  6. Extracts video segments and generates detection reports

- **ai_services.py**: Abstract factory pattern for AI vision services
  - `AIVisionService` base class with `compare_faces()` abstract method
  - Three concrete implementations: `OpenAIVisionService`, `GoogleVisionService`, `AnthropicVisionService`
  - Each service expects JSON responses with `is_match`, `confidence`, and `reasoning` fields
  - Fallback text parsing when JSON parsing fails

- **video_processor.py** (`VideoProcessor` class): Handles all video operations via FFmpeg:
  - YouTube video download using yt-dlp
  - Video validation and metadata extraction using FFprobe
  - Frame extraction at specified intervals (default 1 second)
  - Video segment extraction with 1-second buffer around detected segments
  - Temporary file management in `/tmp/speechextract/`

- **cli.py**: Click-based CLI interface with validation for all user inputs

- **utils.py**: Utility functions for validation, file operations, and dependency checking

- **pricing.py**: Cost estimation and pricing information for AI providers
  - Pricing data updated: January 2025
  - Calculates token usage and costs based on number of frames
  - Provides cost estimates before starting analysis
  - Includes links to current provider pricing pages

### Detection Algorithm

The segment grouping logic in `core.py:_group_detections_into_segments()`:
- Sorts detections by timestamp
- Groups consecutive detections within `frame_interval * 2` gap threshold
- Calculates average confidence per segment
- Adds 1-second buffer before/after each segment during extraction

### Checkpoint & Resume System

The tool automatically saves progress and can resume from interruptions:
- **Auto-checkpoint**: Saves progress every 10 frames to `.speechextract_checkpoint.pkl`
- **Auto-resume**: Automatically detects and resumes from checkpoint on next run
- **Checkpoint data**: Includes video path, frames, detections, and last processed index
- **Triggers**: Saves checkpoint on:
  - Every 10 frames during analysis
  - User interruption (Ctrl+C)
  - API errors (quota/billing issues)
- **Cleanup**: Checkpoint deleted automatically on successful completion
- **Custom checkpoint file**: Use `--checkpoint-file` option to specify custom path

### Cost Estimation

Before processing, the tool calculates and displays estimated API costs:
- **Pre-analysis estimate**: Shows cost breakdown before starting (can skip with `--skip-cost-estimate`)
- **Token calculation**: Estimates input/output tokens based on:
  - Number of frames (video duration / frame interval)
  - Provider-specific token costs per image
  - Text prompt tokens
- **Cost breakdown**: Displays:
  - Total frames to process
  - Input/output token counts
  - Estimated costs (input, output, total, per-frame)
  - Pricing last updated date (January 2025)
  - Link to provider's current pricing page
- **User confirmation**: Prompts user to confirm before proceeding
- **Provider comparison**: pricing.py includes function to compare costs across all providers

## Development Commands

### Setup
```bash
# Install in development mode
pip install -e .

# Install dependencies
pip install -r requirements.txt
```

### Testing
```bash
# Run basic test suite
python test_basic.py

# Check dependency status
python -c "from speechextract.utils import print_dependency_status; print_dependency_status()"
```

### Running the Tool
```bash
# Local video
speechextract video.mp4 speaker.jpg

# YouTube video
speechextract "https://www.youtube.com/watch?v=xyz" speaker.jpg

# With specific provider and settings
speechextract video.mp4 speaker.jpg --provider anthropic --min-duration 30 --confidence 0.9

# Adjust parallel processing (higher = faster but more API load)
speechextract video.mp4 speaker.jpg --max-workers 10

# Skip cost estimate prompt (for automation)
speechextract video.mp4 speaker.jpg --skip-cost-estimate
```

## Environment Configuration

API keys are loaded from `.env` file (never committed to git):
- `OPENAI_API_KEY` - for OpenAI GPT-4 Vision (model: gpt-4o)
- `GOOGLE_API_KEY` - for Google Gemini Vision (model: gemini-1.5-flash)
- `ANTHROPIC_API_KEY` - for Anthropic Claude Vision (model: claude-3-5-sonnet-20241022)

Use `.env.example` as template.

## External Dependencies

**Required system dependencies:**
- FFmpeg - video processing and frame extraction
- FFprobe - video metadata extraction

The code will fail at runtime if these are not installed. Check with `check_dependencies()` in utils.py.

## Output Structure

Organized in subdirectories:
```
output/{video_name}_{speaker_name}_{timestamp}/
├── segment_001_00m15s.mp4
├── segment_002_03m42s.mp4
└── detection_report.json
```

Detection report includes:
- Extraction settings (provider, thresholds, intervals)
- Summary statistics (total detections, segments found, total duration)
- Segment details (filename, path, timestamps, confidence)
- All detection points with timestamps and confidence scores

## Key Implementation Details

### AI Vision Prompts
All three AI services use identical prompts requesting JSON responses with:
- `is_match`: boolean indicating if same person
- `confidence`: float between 0.0-1.0
- `reasoning`: brief explanation

Images are encoded as base64 for OpenAI and Anthropic; PIL Image objects for Google.

### Video Processing
- Frames extracted using `ffmpeg -ss {timestamp} -i {video} -vframes 1`
- Segments extracted using `ffmpeg -ss {start} -i {video} -t {duration} -c copy` (stream copy for speed)
- YouTube downloads use yt-dlp with `format: 'best[ext=mp4]/best'`

### Temporary Files
All temporary files (downloaded videos, extracted frames) stored in `VideoProcessor.temp_dir` and cleaned up via `cleanup_temp_files()` in finally block.

## Performance Optimizations

### Parallel Processing (5-10x speedup)
- **ThreadPoolExecutor** for concurrent API calls (core.py:141-219)
  - Default: 5 parallel workers (configurable with `--max-workers`)
  - Frames processed concurrently instead of sequentially
  - Progress tracked across all workers with tqdm
  - For 600 frames: Sequential ~3000s → Parallel ~600s (5x faster)

### Reference Image Caching
- **Base64 caching** for OpenAI/Anthropic (ai_services.py:42-46)
  - Reference image encoded once and reused for all frames
  - Saves ~50-200ms per frame
- **PIL Image caching** for Google (ai_services.py:150-154)
  - PIL Image object cached and reused
  - Avoids repeated file I/O and image decoding

### Checkpoint Behavior with Parallel Processing
- Checkpoints saved every 10 completed frames (not every 10 workers)
- Progress tracked by `processed_count` variable
- On interruption, saves progress of all completed frames
- KeyboardInterrupt properly shuts down ThreadPoolExecutor

## Code Patterns

### Error Handling
- Frame analysis errors are caught and logged but don't stop the pipeline
- Video processing errors raise exceptions that propagate to CLI
- CLI wraps everything in try/except and exits with status code 1 on error
- **API errors**: Detects quota/billing/rate-limit errors and saves checkpoint before exiting
  - Keywords checked: 'insufficient', 'quota', 'rate limit', 'billing', 'credit'
  - Allows user to fix issue and resume automatically
  - In parallel mode, error from any worker triggers checkpoint save

### Progress Indication
- Uses tqdm for progress bars on frame extraction and segment extraction
- Parallel processing shows unified progress bar across all workers
- Console output with emoji indicators (✅, ❌, 🔍, etc.)
- Shows number of parallel workers being used

## Git Configuration

Default branch is `main` (not master).
