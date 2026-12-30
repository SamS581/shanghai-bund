"""Reassemble the two private Blender parts in their download directory."""
from pathlib import Path
import hashlib
import sys
import tempfile

EXPECTED='cca1212baac4e3b3fe918ac39badfb67acfdabb1db346bd955e0e9eebba5f8ac'


def join(folder):
    target=folder/'Bund-CP1414.blend'
    if target.exists():
        raise FileExistsError(target)
    digest=hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path=Path(temp)/target.name
        with path.open('xb') as out:
            for part in (1,2):
                with (folder/f'{target.name}.{part:03}').open('rb') as src:
                    while data:=src.read(1024*1024):
                        digest.update(data)
                        out.write(data)
        if digest.hexdigest()!=EXPECTED:
            raise ValueError('Parts do not match the verified CP1414 scene')
        target.hardlink_to(path)
    return target


if __name__=='__main__':
    print(join(Path(sys.argv[1] if len(sys.argv)>1 else '.')))
