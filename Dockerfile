# Use an official lightweight Python image
FROM python:3.12-slim

# Set work directory
WORKDIR /app

# Copy project files
COPY . /app

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Run the app (assuming you have an app.py or similar)
CMD ["python", "app.py"]
