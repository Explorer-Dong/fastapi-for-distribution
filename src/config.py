"""
Global Config
"""

import os

from dotenv import load_dotenv

load_dotenv()

# api key
API_KEY = os.getenv("API_KEY")

if API_KEY is None:
    raise RuntimeError("Please set API_KEY to your environment variable.")

# valid t2v output resolution
valid_t2v_size = [
    "720*1280",
    "1280*720",
    "480*832",
    "832*480",
    "704*1280",
    "1280*704",
]

# object storage prefix
OBJECT_STORAGE_PREFIX = os.getenv("OBJECT_STORAGE_PREFIX", "videos")
