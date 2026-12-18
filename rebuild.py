"""Optional full rebuild. From the project root run python rebuild.py."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

from train import prepare
from tune import candidates
from augment import run
from deploy import publish
from benchmark import run as benchmark
from shutil import copyfile
from src.core import REPORT,MODEL
from upgrade import fit as train_wide
from select_v3 import select
from sarcasm import fit as train_sarcasm

URL = ("https://huggingface.co/datasets/asas-ai/BRAD/resolve/"
       "e424cd2664a12a6430c0c0407b5d307447b34b22/unbalanced/train-00000-of-00001-dd16cb17041a076b.parquet")
SHA256 = "8e10f2cb34312d8fd071790539b2e57654fa021531fec3b6b9de0de8d13eb0f7"


def rebuild():
    from prepare_data import setup
    setup()
    folder = Path("work")
    folder.mkdir(exist_ok=True)
    source = folder/"all.parquet"
    if not source.exists():
        urlretrieve(URL, source)
    with source.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("Unexpected BRAD file. Check work/all.parquet before retrying.")
    _, (tr,va,_) = prepare()
    candidates(tr,va,folder)
    run(folder)
    publish(folder)
    copyfile(MODEL,folder/"v2.joblib")
    copyfile(REPORT/"metrics.json",REPORT/"v2.json")
    train_wide(folder)
    for mode in ["balanced","neutral"]:
        select(folder,mode)
        copyfile(folder/(mode+".joblib"),MODEL if mode=="balanced" else MODEL.with_name("neutral.joblib"))
        copyfile(folder/(mode+".json"),REPORT/("metrics.json" if mode=="balanced" else "neutral.json"))
    copyfile(folder/"validation_v3.csv",REPORT/"validation_v3.csv")
    train_sarcasm(folder)
    benchmark()


if __name__=="__main__":
    rebuild()
