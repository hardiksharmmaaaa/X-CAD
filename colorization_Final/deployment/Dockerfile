FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 XCAD_ROOT=/app PORT=8000
WORKDIR /app
COPY backend/requirements.txt /tmp/requirements.txt
# CPU wheels avoid downloading CUDA libraries on a CPU demo host.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/requirements.txt
COPY backend/app ./backend/app
COPY src ./src
COPY models ./models
COPY outputs/knife_finetune/best.pt ./outputs/knife_finetune/best.pt
COPY paired_data ./paired_data
COPY CT_Volumes ./CT_Volumes
COPY deployment/assets.json deployment/verify_assets.py ./deployment/
RUN python deployment/verify_assets.py \
    && useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=4)"
CMD ["sh", "-c", "exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
