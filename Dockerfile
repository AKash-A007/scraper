FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
ARG WITH_ML=1
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_ML" = "1" ]; then pip install --no-cache-dir -r requirements-ml.txt; fi

COPY ytfp ./ytfp
COPY config.yaml ./

RUN useradd -m -u 1000 ytfp && mkdir -p /app/data /app/output && chown -R ytfp /app
USER ytfp
ENV PYTHONUNBUFFERED=1 PATH="/home/ytfp/.local/bin:$PATH"
EXPOSE 9108

HEALTHCHECK --interval=5m --timeout=10s --start-period=20m \
  CMD python -c "import time,sys; sys.exit(time.time()-float(open('/app/data/heartbeat').read())>900)"

# tini = proper signal handling -> graceful shutdown on docker stop
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["sh", "-c", "pip install --user -q -U yt-dlp; python -m ytfp.main validate && exec python -m ytfp.main run"]
