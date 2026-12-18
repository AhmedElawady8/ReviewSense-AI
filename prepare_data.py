"""Fetch the upstream LABR file locally and reconstruct the reproducible split."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from src.core import DATA, ROOT

SOURCE = "https://raw.githubusercontent.com/mohamedadaly/LABR/master/data/reviews.tsv"
DIGEST = "a72f1b8ece766c918dfdb3c31c2a2da4f408dd2f69a24aef5187c85f313edb04"


def verify(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=DIGEST:
            raise ValueError("LABR checksum mismatch. Please verify the original reviews.tsv.")


def setup():
    target=ROOT/"data/raw/reviews.tsv"
    target.parent.mkdir(exist_ok=True,parents=True)
    DATA.parent.mkdir(exist_ok=True,parents=True)
    if not target.exists():
        print("Downloading LABR from the authors' repository...", flush=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            part=Path(tmp)/"reviews.tsv"
            with urlopen(SOURCE,timeout=100) as response,part.open("wb") as output:
                copyfileobj(response,output)
            verify(part)
            part.replace(target)
    verify(target)
    if not DATA.exists():
        from train import prepare
        prepare()
    print("LABR is ready.")


if __name__=="__main__":
    setup()
