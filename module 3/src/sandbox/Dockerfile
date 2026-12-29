# Use Python 3.11 as the base image
FROM python:3.11-slim

# Create working directory
WORKDIR /workspace

# Install scientific Python libraries
RUN pip install --no-cache-dir \
    numpy \
    pandas \
    scipy \
    scikit-learn \
    matplotlib

# Create a non-root user
RUN useradd --create-home --uid 10001 appuser

RUN chown -R 10001:10001 /workspace
# Run code as a normal user, not root
USER 10001:10001

# Default command
CMD ["python", "--version"]