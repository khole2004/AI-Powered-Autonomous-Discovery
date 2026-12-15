# Docker Sandbox Security Configuration

# Maximum memory allowed
MEMORY_LIMIT = "512m"

# Maximum CPU allowed
CPU_LIMIT = 1.0

# Maximum number of processes
PID_LIMIT = 64

# Default execution time
DEFAULT_TIMEOUT = 30

# Maximum execution time
MAX_TIMEOUT = 120

# Maximum debugging attempts
MAX_ATTEMPTS = 5

# Disable internet access
NETWORK_MODE = "none"

# Make the root filesystem read-only
READ_ONLY = True

# Remove unnecessary Linux capabilities
DROP_CAPABILITIES = ["ALL"]

# Additional security settings
SECURITY_OPTIONS = [
    "no-new-privileges:true"
]