"""Download the pinned Huginn-0125 checkpoint into the Hugging Face cache, without credentials.

The weights are public (Apache-2.0).  About 15.7 GB.  Everything else in this project
loads the model offline from that cache (src/lm_common.py).

Run from the project root:  ./run.sh python src/get_model.py
"""
from __future__ import annotations

import os

# the same two constants as in src/lm_common.py (not imported, because that module switches the hub to offline mode)
REPO_ID = "tomg-group-umd/huginn-0125"
REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"


def main() -> None:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"      # never send a stored account token
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download
    path = snapshot_download(REPO_ID, revision=REVISION, token=False)
    print("snapshot at", path)
    print("check it with: ./run.sh python src/p3_pilot.py   (hashes every file and compares the weights with the published values)")


if __name__ == "__main__":
    main()
