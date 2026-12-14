"""Baixa o MovieLens 100k do site oficial do GroupLens para data/ml-100k.

O dataset não fica versionado no repositório porque a licença do MovieLens
não permite redistribuir os dados: https://files.grouplens.org/datasets/movielens/ml-100k-README.txt
"""
import io
import os
import sys
import urllib.request
import zipfile

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def extract(zip_bytes, dest=DATA_ROOT):
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(dest)
    return os.path.join(dest, "ml-100k")


def main():
    target = os.path.join(DATA_ROOT, "ml-100k", "u.data")
    if os.path.exists(target):
        print("MovieLens 100k já está em data/ml-100k.")
        return
    print(f"Baixando {URL} ...")
    with urllib.request.urlopen(URL) as resp:
        path = extract(resp.read())
    print(f"Pronto: {os.path.normpath(path)}")


if __name__ == "__main__":
    sys.exit(main())
