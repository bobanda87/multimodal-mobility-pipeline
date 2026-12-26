# Build from the repository root: docker build -f api/Dockerfile .
FROM public.ecr.aws/lambda/python:3.12

# LightGBM (live prediction) needs the OpenMP runtime
RUN dnf install -y libgomp && dnf clean all

COPY api/requirements.txt ${LAMBDA_TASK_ROOT}/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# The DuckDB httpfs extension is not baked into the image: that step hung under x86_64 emulation on
# Apple Silicon. api/db.py installs it on first use (into /tmp), which costs a download per cold start.

# The data monitor's source definitions and gap rules (source health), and the prediction features (live prediction)
COPY monitor/__init__.py monitor/checks.py monitor/gap_report.py ${LAMBDA_TASK_ROOT}/monitor/
COPY prediction/__init__.py prediction/build_dataset.py prediction/live.py prediction/s3db.py ${LAMBDA_TASK_ROOT}/prediction/
COPY prediction/reference ${LAMBDA_TASK_ROOT}/prediction/reference
COPY api ${LAMBDA_TASK_ROOT}/api
CMD ["api.main.handler"]
