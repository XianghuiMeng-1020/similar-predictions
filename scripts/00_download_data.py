"""Download the Open University Learning Analytics Dataset (OULAD) and verify it.

Source : https://doi.org/10.6084/m9.figshare.5081998.v1  (CC BY 4.0)
Direct : https://ndownloader.figshare.com/files/8606371

The archive is unpacked to ``data/raw/oulad`` (or ``$OULAD_DIR``). Every file is
checked against the SHA-256 digests below; the pipeline is only guaranteed to
reproduce the reported numbers on byte-identical inputs.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from educator_review_dp import config  # noqa: E402

URL = "https://ndownloader.figshare.com/files/8606371"
ZIP_SHA256 = "90dda45037939953f979072fa70a809ebe07e90ec783c408762af7698a3825ec"
FILES = {
    "assessments.csv": "8cc738fb88ad760571d6f2a23059bfee0ffcae3bcd830514c9cbd5c6d5a046f1",
    "courses.csv": "4f16eee7454b15e109b0a21a0e43be820e6846ed6f9301bb7feb5ab5ad737a75",
    "studentAssessment.csv": "fd5320786328d05af841ee7dd4b5871b9dada3b9fe9d6a3642b2f42635510a6e",
    "studentInfo.csv": "7e6f3e474a5eee00639d2a414a6c7e928745823c2d2c2563ca1780145f99b0d6",
    "studentRegistration.csv": "0d32676285372aaf2e7a80304e5b274b4fba24313e2ca4c04317225e1ec90170",
    "studentVle.csv": "52668253d876c5becbcb72185977152700cecab2942aca807fecc3dd54b937f0",
    "vle.csv": "d1b28303dea802ad87b4484e1196e878e06824850b9a4fe8aa34693439fe87e9",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(directory: Path) -> bool:
    return all((directory / name).exists() and sha256(directory / name) == want for name, want in FILES.items())


def main() -> None:
    raw = config.RAW
    if verified(raw):
        print(f"OULAD already present and verified in {raw}")
        return
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "anonymisedData.zip"
    if not archive.exists() or sha256(archive) != ZIP_SHA256:
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL) as response, archive.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    if sha256(archive) != ZIP_SHA256:
        raise SystemExit("archive checksum mismatch")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(raw)
    archive.unlink()
    bad = [name for name, want in FILES.items() if sha256(raw / name) != want]
    if bad:
        raise SystemExit(f"checksum mismatch: {bad}")
    print(f"OULAD verified in {raw}")


if __name__ == "__main__":
    main()
