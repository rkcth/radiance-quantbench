FROM python:3.12-slim

LABEL org.opencontainers.image.title="Radiance QuantBench" \
      org.opencontainers.image.description="Quantization discrimination benchmark suite for Radiance inference servers" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://codeberg.org/rkcth/radiance-quantbench"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    TF_CPP_MIN_LOG_LEVEL=3 \
    NLTK_DATA=/usr/local/share/nltk_data

# Minimal OS libraries for BigCodeBench-Hard (soundfile, pytesseract, opencv) and PNG scorecards (fonts)
RUN apt-get update && apt-get install -y --no-install-recommends \
        fonts-dejavu-core \
        fonts-liberation \
        libgomp1 \
        libsndfile1 \
        tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Pre-install IFBench verifier deps + BigCodeBench-Hard scientific stack (CPU-only)
RUN pip install --upgrade pip && pip install \
        "numpy>=1.26,<2.0" \
        "scipy>=1.13,<1.14" \
        "pandas>=2.2,<2.3" \
        "matplotlib>=3.8,<3.10" \
        "seaborn>=0.13" \
        "scikit-learn>=1.5,<1.7" \
        "statsmodels>=0.14" \
        "opencv-python-headless>=4.10" \
        "pillow>=10.4" \
        "geopandas>=1.0" \
        "shapely>=2.0" \
        "librosa>=0.10" \
        "soundfile>=0.12" \
        "gensim>=4.3.3" \
        "tensorflow-cpu>=2.16,<2.19" \
        "beautifulsoup4>=4.12" \
        "lxml>=5.2" \
        "pyquery>=2.0" \
        "requests>=2.32" \
        "chardet>=5.2" \
        "Faker>=30.0" \
        "Flask>=3.0" \
        "Flask-Login>=0.6" \
        "Flask-Mail>=0.10" \
        "Flask-WTF>=1.2" \
        "WTForms>=3.1" \
        "Werkzeug>=3.0" \
        "cryptography>=43.0" \
        "pycryptodome>=3.20" \
        "rsa>=4.9" \
        "openpyxl>=3.1" \
        "xlwt>=1.3" \
        "python-docx>=1.1" \
        "python-Levenshtein>=0.26" \
        "pytesseract>=0.3.13" \
        "psutil>=6.0" \
        "pytz>=2024.1" \
        "regex>=2024.9" \
        "wordcloud>=1.9" \
        "absl-py>=2.1" \
        "emoji>=2.12" \
        "immutabledict>=4.2" \
        "langdetect>=1.0.9" \
        "nltk>=3.9" \
        "syllapy>=0.7" \
        "pytest>=8.0"

# Pre-download all NLTK corpora needed by allenai/IFBench & BigCodeBench-Hard
RUN python3 -c "import nltk; [nltk.download(p, download_dir='/usr/local/share/nltk_data', quiet=True) for p in ('punkt', 'punkt_tab', 'stopwords', 'cmudict', 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'vader_lexicon')]" \
    && chmod -R go-w /usr/local/share/nltk_data

WORKDIR /app
COPY LICENSE THIRD_PARTY_NOTICES.md README.md pyproject.toml /app/
COPY radiance_quantbench /app/radiance_quantbench
COPY tests /app/tests

RUN pip install --no-deps .

WORKDIR /out
ENTRYPOINT ["radiance-quantbench"]
CMD ["--help"]
