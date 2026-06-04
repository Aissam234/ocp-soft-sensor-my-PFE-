# Use official Python lightweight image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all application code (models, data, python scripts)
# (.dockerignore will filter out unnecessary files)
COPY . .

# Expose the API port
EXPOSE 5000

# Start the Flask app
CMD ["python", "app.py"]
