import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
WORK = Path(os.environ.get('MOVIE_WORK', ROOT / 'work')).resolve()
RESULTS = ROOT / 'results'
ESTIMATES = Path(os.environ.get('MOVIE_ESTIMATES', RESULTS)).resolve()
