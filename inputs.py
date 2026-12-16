"""Import only required CSVs from a local MovieLens 25M directory or zip."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from paths import DATA


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(directory=DATA):
    for name, expected in json.loads((DATA/'sha256.json').read_text()).items():
        file = directory / name
        if not file.is_file() or sha(file) != expected:
            raise ValueError(f'Missing or changed input {file}. Run python inputs.py PATH_TO_ML_25M.')
    print('All five MovieLens input hashes match.')


def install(source):
    with TemporaryDirectory(dir=DATA) as temp:
        stage = Path(temp)
        names = json.loads((DATA/'sha256.json').read_text())
        if source.is_dir():
            for name in names:
                shutil.copyfile(source / name, stage / name)
        else:
            with ZipFile(source) as archive:
                for name in names:
                    with archive.open('ml-25m/' + name) as src, (stage/name).open('wb') as out:
                        shutil.copyfileobj(src, out)
        verify(stage)
        for name in names:
            if (DATA/name).exists() and sha(DATA/name) != names[name]:
                raise FileExistsError(f'Refusing to replace a different copy of {name}')
        for name in names:
            if not (DATA/name).exists():
                (stage/name).rename(DATA/name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='?')
    arg = parser.parse_args()
    install(arg.source) if arg.source else verify()
