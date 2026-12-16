"""Generate four local interactives without contacting the website."""
import shutil
import subprocess
import sys
from paths import WORK, ROOT

def export():
    viewer = WORK / 'viewer'
    shutil.copytree(ROOT / 'viewer', viewer, dirs_exist_ok=True)
    dest = viewer / 'assets/jsons'
    for module, name in [
        ('analysis.movie_dimension_explorer', 'movie-dimensions'),
        ('preference_prior.explorer', 'movie-preference-prior'),
        ('preference_prior.factor_structure.movie_examples', None),
        ('preference_prior.factor_structure.explorer', 'movie-preference-factors'),
        ('preference_prior.factor_structure.upload_assets', None),
    ]:
        args = ['--output', str(dest / (name + '.json'))] if name else []
        subprocess.run([sys.executable, '-m', module, *args], cwd=ROOT, check=True)

if __name__ == '__main__':
    export()
