FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY run.py non_top_1_privacy_transfer_metrics.py ./
COPY src/ src/
COPY configs/ configs/
COPY proofs/check_examples.py proofs/
COPY reproducibility/check_operator.py reproducibility/
RUN python proofs/check_examples.py && python reproducibility/check_operator.py
CMD ["python", "run.py", "demo", "--out", "work/demo"]
