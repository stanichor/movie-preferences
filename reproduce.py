"""Rebuild all four interactives from MovieLens and the published estimates."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args, single=True):
    env = os.environ.copy()
    env.pop('MOVIE_ESTIMATES', None)
    env.pop('MOVIE_WORK', None)
    if single:
        for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):
            env[key] = '1'
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-threads', action='store_true',
                        help='Inherit BLAS thread settings for movie dimensions (can be much slower)')
    options = parser.parse_args()
    run('verify.py')
    run('estimate.py','dimensions',single=not options.original_threads)
    run('estimate.py','factors')
    run('export.py')
    run('verify.py','--assets')
