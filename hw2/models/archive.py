"""Загрузка и проверка двух файлов датасета в рабочей директории."""
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

URL = ("https://dl.dropboxusercontent.com/scl/fi/8rm667v3e6pfcyptjkdpb/"
       "zen_dataset.tar.gz?rlkey=5yt0i7ha7ma0shq2mez33hz1x&dl=1")
SHA256 = "fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3"


def prepare():
    dest = Path("data/zen_dataset")
    dest.mkdir(parents=True, exist_ok=True)
    inputs = [dest / "user_ratings.gz", dest / "item_meta.gz"]
    if all(p.is_file() for p in inputs):
        return
    archive = Path("data/zen_dataset.tar.gz")
    # Поддерживается ручная загрузка в рабочий каталог Colab.
    if Path("zen_dataset.tar.gz").is_file():
        archive = Path("zen_dataset.tar.gz")
    if not archive.exists():
        temp = archive.with_suffix(".part")
        subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", str(temp), URL], check=True)
        temp.replace(archive)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Контрольная сумма {archive} не совпала. Проверьте скачанный архив.")
    with tarfile.open(archive, "r:gz") as source:
        for path in inputs:
            name = "zen_dataset/" + path.name
            temp = path.with_suffix(".part")
            with source.extractfile(name) as f, temp.open("wb") as out:
                shutil.copyfileobj(f, out)
            temp.replace(path)
