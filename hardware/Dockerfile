FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends clang libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
WORKDIR /bench
COPY . .
ENV OMP_NUM_THREADS=1
CMD ["python", "hardware/compare.py", "linux"]
