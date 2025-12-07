FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . .

RUN pip install --upgrade pip build

RUN python3 -m build --wheel

RUN pip install dist/*.whl

RUN pip install numpy

CMD ["python3", "tests/test_mac.py"]