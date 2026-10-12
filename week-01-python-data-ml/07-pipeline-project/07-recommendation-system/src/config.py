"""Central configuration: paths and constants used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
LIKE_THRESHOLD = 4.0      # rating >= 4.0 means "the user liked it"
TOP_K = 10                # how many recommendations we return / evaluate
MIN_USER_RATINGS = 5      # users with fewer ratings are dropped
TEST_FRACTION = 0.2       # share of each user's ratings held out for testing
