FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies required for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files into the container
COPY . .

# Ensure the upload and steps directories exist
RUN mkdir -p static/uploads static/steps

# Expose port 7860, which is the default required port for Hugging Face Spaces
EXPOSE 7860

# Run the Flask app on port 7860
CMD ["flask", "run", "--host=0.0.0.0", "--port=7860"]
