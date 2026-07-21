# 1. Start from an official Python base image
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy the requirements file first (for better build caching)
COPY requirements-docker.txt .

# 4. Install Python dependencies
RUN pip install --no-cache-dir -r requirements-docker.txt

# 5. Copy the application code and the model
COPY app/ ./app/
COPY models/ ./models/

# 6. Expose the port the app will run on
EXPOSE 8000

# 7. Command to start the server when the container runs
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]