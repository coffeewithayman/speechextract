#!/usr/bin/env python3
"""
Basic test script for SpeechExtract functionality.
Run this to verify the installation and basic components work.
"""

import os
import sys
from pathlib import Path

# Add the package to Python path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test that all modules can be imported."""
    print("🔧 Testing imports...")

    try:
        from speechextract import __version__
        print(f"✅ SpeechExtract version: {__version__}")
    except ImportError as e:
        print(f"❌ Failed to import speechextract: {e}")
        return False

    try:
        from speechextract.cli import main
        print("✅ CLI module imported")
    except ImportError as e:
        print(f"❌ Failed to import CLI: {e}")
        return False

    try:
        from speechextract.core import SpeechExtractor
        print("✅ Core module imported")
    except ImportError as e:
        print(f"❌ Failed to import core: {e}")
        return False

    try:
        from speechextract.ai_services import get_vision_service
        print("✅ AI services module imported")
    except ImportError as e:
        print(f"❌ Failed to import AI services: {e}")
        return False

    try:
        from speechextract.video_processor import VideoProcessor
        print("✅ Video processor module imported")
    except ImportError as e:
        print(f"❌ Failed to import video processor: {e}")
        return False

    try:
        from speechextract.utils import validate_video_source, check_dependencies
        print("✅ Utils module imported")
    except ImportError as e:
        print(f"❌ Failed to import utils: {e}")
        return False

    return True

def test_dependencies():
    """Test external dependencies."""
    print("\n🔧 Testing dependencies...")

    from speechextract.utils import check_dependencies, print_dependency_status

    deps = check_dependencies()
    print_dependency_status()

    if not all(deps.values()):
        print("⚠️  Some dependencies are missing. Install them for full functionality.")
        return False

    return True

def test_ai_services():
    """Test AI service initialization (without API calls)."""
    print("\n🔧 Testing AI service initialization...")

    from speechextract.ai_services import get_vision_service

    # Test service factory without API keys (should not fail)
    services = ['openai', 'google', 'anthropic']

    for service in services:
        try:
            # This should work even without API keys
            vision_service = get_vision_service(service, api_key="dummy_key")
            print(f"✅ {service.capitalize()} service factory works")
        except ValueError as e:
            if "API key required" in str(e):
                print(f"✅ {service.capitalize()} service correctly requires API key")
            else:
                print(f"❌ {service.capitalize()} service error: {e}")
                return False
        except Exception as e:
            print(f"❌ {service.capitalize()} service unexpected error: {e}")
            return False

    return True

def test_video_processor():
    """Test video processor basic functionality."""
    print("\n🔧 Testing video processor...")

    from speechextract.video_processor import VideoProcessor

    try:
        processor = VideoProcessor()
        print("✅ VideoProcessor initialized")

        # Test URL validation
        test_urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
            "not_a_url"
        ]

        for url in test_urls:
            is_youtube = processor.is_youtube_url(url)
            expected = url.startswith("https://")
            if is_youtube == expected:
                print(f"✅ URL validation: {url[:30]}... -> {is_youtube}")
            else:
                print(f"❌ URL validation failed: {url}")
                return False

        return True

    except Exception as e:
        print(f"❌ VideoProcessor error: {e}")
        return False

def test_utils():
    """Test utility functions."""
    print("\n🔧 Testing utilities...")

    from speechextract.utils import (
        validate_video_source,
        is_youtube_url,
        sanitize_filename,
        format_duration
    )

    try:
        # Test filename sanitization
        test_names = [
            "normal_filename",
            "file with spaces",
            "file<>:with|bad?chars*",
            "very_long_filename_that_exceeds_normal_limits_and_should_be_truncated_to_reasonable_length_for_filesystem_compatibility"
        ]

        for name in test_names:
            sanitized = sanitize_filename(name)
            print(f"✅ Filename sanitized: '{name[:20]}...' -> '{sanitized[:20]}...'")

        # Test duration formatting
        durations = [30, 90, 3661]  # 30s, 1:30, 1:01:01
        expected = ["00:30", "01:30", "01:01:01"]

        for duration, exp in zip(durations, expected):
            formatted = format_duration(duration)
            if formatted == exp:
                print(f"✅ Duration format: {duration}s -> {formatted}")
            else:
                print(f"❌ Duration format error: {duration}s -> {formatted} (expected {exp})")
                return False

        return True

    except Exception as e:
        print(f"❌ Utils error: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 SpeechExtract Basic Test Suite")
    print("=" * 50)

    tests = [
        ("Import Tests", test_imports),
        ("Dependency Tests", test_dependencies),
        ("AI Service Tests", test_ai_services),
        ("Video Processor Tests", test_video_processor),
        ("Utility Tests", test_utils),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\n📋 {test_name}")
        print("-" * 30)

        try:
            if test_func():
                print(f"✅ {test_name} PASSED")
                passed += 1
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} ERROR: {e}")

    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! SpeechExtract is ready to use.")
        print("\n📝 Next steps:")
        print("1. Set up your API keys in .env file")
        print("2. Try: speechextract --help")
        print("3. Test with a sample video and speaker image")
        return True
    else:
        print("⚠️  Some tests failed. Check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)