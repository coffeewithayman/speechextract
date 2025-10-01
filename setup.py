from setuptools import setup, find_packages

setup(
    name="speechextract",
    version="1.0.0",
    description="Extract video segments containing a specific speaker using AI vision models",
    author="SpeechExtract Team",
    packages=find_packages(),
    install_requires=[
        "click>=8.0.0",
        "openai>=1.0.0",
        "google-generativeai>=0.3.0",
        "anthropic>=0.7.0",
        "yt-dlp>=2023.0.0",
        "opencv-python>=4.8.0",
        "tqdm>=4.65.0",
        "requests>=2.31.0",
        "pillow>=10.0.0",
        "python-dotenv>=1.0.0",
    ],
    entry_points={
        "console_scripts": [
            "speechextract=speechextract.cli:main",
        ],
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)