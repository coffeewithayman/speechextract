import click
import os
import sys
from pathlib import Path
from typing import Optional

from .core import SpeechExtractor
from .utils import validate_video_source, validate_image_file
from .pricing import format_cost_estimate


@click.command()
@click.argument('video_source', type=str)
@click.argument('speaker_image', type=click.Path(exists=True))
@click.option('--provider', type=click.Choice(['openai', 'google', 'anthropic']),
              default='openai', help='AI service provider to use for face detection')
@click.option('--min-duration', type=int, default=15,
              help='Minimum segment length in seconds')
@click.option('--confidence', type=float, default=0.8,
              help='Detection confidence threshold (0.0-1.0)')
@click.option('--output-dir', type=click.Path(), default=None,
              help='Custom output directory (default: current directory)')
@click.option('--interval', type=float, default=1.0,
              help='Frame sampling interval in seconds')
@click.option('--api-key', type=str, default=None,
              help='API key for the chosen provider (or set via environment)')
@click.option('--checkpoint-file', type=click.Path(), default=None,
              help='Custom checkpoint file path (default: .speechextract_checkpoint.pkl)')
@click.option('--skip-cost-estimate', is_flag=True, default=False,
              help='Skip cost estimate and confirmation prompt')
@click.option('--max-workers', type=int, default=5,
              help='Maximum number of parallel API workers (default: 5)')
@click.version_option(version='1.0.0')
def main(video_source: str, speaker_image: str, provider: str, min_duration: int,
         confidence: float, output_dir: Optional[str], interval: float,
         api_key: Optional[str], checkpoint_file: Optional[str], skip_cost_estimate: bool,
         max_workers: int):
    """Extract video segments containing a specific speaker using AI vision models.

    VIDEO_SOURCE: YouTube URL or path to local MP4 file
    SPEAKER_IMAGE: Path to reference image of the target speaker
    """
    try:
        # Set default checkpoint file if not provided
        if checkpoint_file is None:
            checkpoint_file = str(Path.cwd() / ".speechextract_checkpoint.pkl")

        # Check if checkpoint exists
        checkpoint_exists = Path(checkpoint_file).exists()

        # Validate inputs (skip if resuming from checkpoint)
        if not checkpoint_exists:
            if not validate_video_source(video_source):
                click.echo("Error: Invalid video source. Must be a YouTube URL or existing MP4 file.", err=True)
                sys.exit(1)

            if not validate_image_file(speaker_image):
                click.echo("Error: Invalid speaker image. Must be a valid image file.", err=True)
                sys.exit(1)

            if not (0.0 <= confidence <= 1.0):
                click.echo("Error: Confidence must be between 0.0 and 1.0.", err=True)
                sys.exit(1)

            if min_duration < 1:
                click.echo("Error: Minimum duration must be at least 1 second.", err=True)
                sys.exit(1)

            if interval <= 0:
                click.echo("Error: Frame sampling interval must be greater than 0.", err=True)
                sys.exit(1)

        # Set output directory
        if output_dir is None:
            output_dir = Path.cwd()
        else:
            output_dir = Path(output_dir)

        # Create output directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)

        # Validate max_workers
        if max_workers < 1:
            click.echo("Error: max-workers must be at least 1.", err=True)
            sys.exit(1)

        # Initialize extractor with checkpoint support
        extractor = SpeechExtractor(
            provider=provider,
            api_key=api_key,
            min_duration=min_duration,
            confidence_threshold=confidence,
            frame_interval=interval,
            output_dir=output_dir,
            checkpoint_file=checkpoint_file,
            max_workers=max_workers
        )

        # Show cost estimate and get confirmation (skip if resuming from checkpoint)
        if not checkpoint_exists and not skip_cost_estimate:
            try:
                click.echo("\n📊 Calculating cost estimate...")
                estimate = extractor.get_cost_estimate(video_source)
                click.echo("\n" + format_cost_estimate(estimate))
                click.echo(f"\nVideo duration: {estimate['video_duration']:.1f} seconds")
                click.echo(f"Frame interval: {estimate['frame_interval']:.1f} seconds")
                click.echo("")

                # Ask for confirmation
                if not click.confirm("Do you want to proceed with the analysis?", default=True):
                    click.echo("❌ Analysis cancelled by user.")
                    sys.exit(0)

                click.echo("")
            except Exception as e:
                click.echo(f"⚠️  Could not calculate cost estimate: {e}")
                click.echo("Continuing without cost estimate...")

        # Run extraction
        if checkpoint_exists:
            click.echo("🔄 Checkpoint detected - automatically resuming from last saved position...")
        else:
            click.echo(f"Starting speech extraction with {provider} provider...")
            click.echo(f"Video source: {video_source}")
            click.echo(f"Speaker image: {speaker_image}")
            click.echo(f"Min duration: {min_duration}s, Confidence: {confidence}")

        segments = extractor.extract_segments(video_source, speaker_image)

        if segments:
            click.echo(f"\n✅ Successfully extracted {len(segments)} segments!")
            for i, segment in enumerate(segments, 1):
                click.echo(f"  {i}. {segment['filename']} ({segment['duration']:.1f}s)")
        else:
            click.echo("\n⚠️  No segments found matching the criteria.")

    except KeyboardInterrupt:
        click.echo("\n\n❌ Operation cancelled by user.", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"\n❌ Error: {str(e)}", err=True)
        sys.exit(1)


if __name__ == '__main__':
    main()