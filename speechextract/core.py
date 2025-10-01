import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from .ai_services import get_vision_service
from .video_processor import VideoProcessor


class SpeechExtractor:
    """Main class for extracting speech segments from videos."""

    def __init__(self,
                 provider: str = 'openai',
                 api_key: Optional[str] = None,
                 min_duration: int = 15,
                 confidence_threshold: float = 0.8,
                 frame_interval: float = 1.0,
                 output_dir: Optional[Path] = None):
        """
        Initialize SpeechExtractor.

        Args:
            provider: AI service provider ('openai', 'google', 'anthropic')
            api_key: API key for the chosen provider
            min_duration: Minimum segment duration in seconds
            confidence_threshold: Minimum confidence for face matches
            frame_interval: Interval between extracted frames in seconds
            output_dir: Directory to save extracted segments
        """
        self.provider = provider
        self.min_duration = min_duration
        self.confidence_threshold = confidence_threshold
        self.frame_interval = frame_interval
        self.output_dir = output_dir or Path.cwd()

        # Initialize services
        self.vision_service = get_vision_service(provider, api_key)
        self.video_processor = VideoProcessor()

    def extract_segments(self, video_source: str, speaker_image: str) -> List[Dict]:
        """Extract segments containing the target speaker.

        Args:
            video_source: YouTube URL or path to local video file
            speaker_image: Path to reference image of target speaker

        Returns:
            List of segment information dictionaries
        """
        try:
            # Step 1: Prepare video file
            print("📹 Preparing video...")
            if self.video_processor.is_youtube_url(video_source):
                print("🔄 Downloading video from YouTube...")
                video_path = self.video_processor.download_youtube_video(video_source)
                video_name = Path(video_path).stem
            else:
                if not self.video_processor.validate_video_file(video_source):
                    raise ValueError(f"Invalid video file: {video_source}")
                video_path = video_source
                video_name = Path(video_source).stem

            print(f"✅ Video ready: {video_name}")

            # Step 2: Extract frames
            print("🎬 Extracting frames...")
            frames = self.video_processor.extract_frames(video_path, self.frame_interval)
            print(f"✅ Extracted {len(frames)} frames")

            # Step 3: Analyze frames for speaker detection
            print("🔍 Analyzing frames for speaker detection...")
            detections = []

            for timestamp, frame_path in tqdm(frames, desc="Analyzing frames"):
                try:
                    is_match, confidence = self.vision_service.compare_faces(speaker_image, frame_path)

                    if is_match and confidence >= self.confidence_threshold:
                        detections.append({
                            'timestamp': timestamp,
                            'confidence': confidence,
                            'frame_path': frame_path
                        })
                        print(f"✅ Speaker detected at {timestamp:.1f}s (confidence: {confidence:.2f})")

                except Exception as e:
                    print(f"⚠️  Error analyzing frame at {timestamp:.1f}s: {e}")
                    continue

            print(f"✅ Found {len(detections)} positive detections")

            # Step 4: Group detections into continuous segments
            print("📊 Grouping detections into segments...")
            segments = self._group_detections_into_segments(detections)
            print(f"✅ Found {len(segments)} potential segments")

            # Step 5: Filter segments by minimum duration
            valid_segments = [s for s in segments if s['duration'] >= self.min_duration]
            print(f"✅ {len(valid_segments)} segments meet minimum duration ({self.min_duration}s)")

            # Step 6: Extract video segments
            if valid_segments:
                print("✂️  Extracting video segments...")
                extracted_segments = self._extract_video_segments(
                    video_path, video_name, speaker_image, valid_segments
                )

                # Step 7: Save detection report
                self._save_detection_report(video_name, speaker_image, extracted_segments, detections)

                return extracted_segments
            else:
                print("❌ No segments found matching criteria")
                return []

        except Exception as e:
            print(f"❌ Error during extraction: {e}")
            raise
        finally:
            # Cleanup temporary files
            self.video_processor.cleanup_temp_files()

    def _group_detections_into_segments(self, detections: List[Dict]) -> List[Dict]:
        """Group consecutive detections into continuous segments."""
        if not detections:
            return []

        # Sort detections by timestamp
        detections.sort(key=lambda x: x['timestamp'])

        segments = []
        current_segment = {
            'start': detections[0]['timestamp'],
            'end': detections[0]['timestamp'],
            'detections': [detections[0]]
        }

        for detection in detections[1:]:
            # If detection is within reasonable gap of current segment, extend it
            gap = detection['timestamp'] - current_segment['end']

            if gap <= self.frame_interval * 2:  # Allow some gap between detections
                current_segment['end'] = detection['timestamp']
                current_segment['detections'].append(detection)
            else:
                # Finalize current segment and start new one
                current_segment['duration'] = current_segment['end'] - current_segment['start']
                current_segment['avg_confidence'] = sum(d['confidence'] for d in current_segment['detections']) / len(current_segment['detections'])
                segments.append(current_segment)

                current_segment = {
                    'start': detection['timestamp'],
                    'end': detection['timestamp'],
                    'detections': [detection]
                }

        # Don't forget the last segment
        current_segment['duration'] = current_segment['end'] - current_segment['start']
        current_segment['avg_confidence'] = sum(d['confidence'] for d in current_segment['detections']) / len(current_segment['detections'])
        segments.append(current_segment)

        return segments

    def _extract_video_segments(self, video_path: str, video_name: str, speaker_image: str, segments: List[Dict]) -> List[Dict]:
        """Extract video segments and save them."""
        speaker_name = Path(speaker_image).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create output directory
        output_subdir = self.output_dir / f"{video_name}_{speaker_name}_{timestamp}"
        output_subdir.mkdir(parents=True, exist_ok=True)

        extracted_segments = []

        for i, segment in enumerate(tqdm(segments, desc="Extracting segments"), 1):
            # Add buffer around segment for more natural boundaries
            buffer = 1.0  # 1 second buffer
            start_time = max(0, segment['start'] - buffer)
            end_time = segment['end'] + buffer

            # Format timestamp for filename
            start_mins = int(start_time // 60)
            start_secs = int(start_time % 60)
            filename = f"segment_{i:03d}_{start_mins:02d}m{start_secs:02d}s.mp4"
            output_path = output_subdir / filename

            try:
                self.video_processor.extract_video_segment(
                    video_path, start_time, end_time, str(output_path)
                )

                segment_info = {
                    'filename': filename,
                    'path': str(output_path),
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time,
                    'avg_confidence': segment['avg_confidence'],
                    'detections_count': len(segment['detections'])
                }

                extracted_segments.append(segment_info)
                print(f"✅ Extracted: {filename}")

            except Exception as e:
                print(f"❌ Failed to extract segment {i}: {e}")
                continue

        return extracted_segments

    def _save_detection_report(self, video_name: str, speaker_image: str, segments: List[Dict], detections: List[Dict]):
        """Save detailed detection report as JSON."""
        speaker_name = Path(speaker_image).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        output_subdir = self.output_dir / f"{video_name}_{speaker_name}_{timestamp}"
        report_path = output_subdir / "detection_report.json"

        report = {
            'video_name': video_name,
            'speaker_name': speaker_name,
            'extraction_timestamp': timestamp,
            'settings': {
                'provider': self.provider,
                'min_duration': self.min_duration,
                'confidence_threshold': self.confidence_threshold,
                'frame_interval': self.frame_interval
            },
            'summary': {
                'total_detections': len(detections),
                'segments_found': len(segments),
                'total_extracted_duration': sum(s['duration'] for s in segments)
            },
            'segments': segments,
            'all_detections': [
                {
                    'timestamp': d['timestamp'],
                    'confidence': d['confidence']
                } for d in detections
            ]
        }

        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"📊 Detection report saved: {report_path}")