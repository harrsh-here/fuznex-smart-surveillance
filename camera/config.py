import os
from pathlib import Path
from dotenv import load_dotenv

# Locate the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from the root .env file
load_dotenv(BASE_DIR / ".env")


def get_camera_url():
    """Return the configured camera stream URL."""

    url = os.getenv("CAMERA_URL", "").strip()

    if not url or "YOUR_CAMERA_IP" in url:
        raise ValueError(
            "CAMERA_URL is not configured. "
            "Please update your .env file."
        )

    return url