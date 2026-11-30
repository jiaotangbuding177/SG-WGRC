# Complete the public upstream core build described in README.md first.
FROM sgwgrc/openclaw-core:ec9c1a1
USER root
ENV VIRTUAL_ENV=/opt/eval-venv \
    PATH=/opt/eval-venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    CHROMIUM_PATH=/usr/bin/chromium \
    PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 \
    LANG=C.UTF-8

# The public sample uses editable Office files, UTF-8 text, calendars and HTML.
# Debian security updates determine the installed system package revisions.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 python3-venv coreutils jq git ripgrep zip unzip \
    libreoffice-writer libreoffice-calc libreoffice-impress libreoffice-draw \
    poppler-utils pandoc qpdf tesseract-ocr tesseract-ocr-chi-sim \
    chromium fonts-noto-cjk fonts-liberation2 fontconfig \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv "$VIRTUAL_ENV"

# These specific versions were present in the recorded lab archive.
RUN python -m pip install --no-cache-dir \
      python-docx==1.2.0 python-pptx==1.0.2 openpyxl==3.1.5 \
      lxml==6.1.3 Pillow==12.3.0 playwright==1.63.0 \
      icalendar==7.3.0 pypdf==6.19.0 reportlab==5.0.1 \
 && python -m pip check

# The mounted episode workspace and transport directories must allow UID 1000 to write.
USER node
WORKDIR /workspace
RUN openclaw --version | grep -E '2026\.9\.5.*ec9c1a1' \
 && python -c "import docx, pptx, openpyxl, icalendar, lxml, PIL, playwright, pypdf, reportlab" \
 && chromium --version && soffice --version && command -v timeout
HEALTHCHECK NONE
CMD ["openclaw", "--version"]
