FROM python:3.12-slim
WORKDIR /app
COPY index.html server.py ./
COPY rag_docs ./rag_docs
CMD ["python", "server.py"]
