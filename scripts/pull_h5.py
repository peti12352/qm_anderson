"""Pull an HDF5 file over SSH using base64 (robust when scp is flaky)."""
from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path
import subprocess
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("host")
    parser.add_argument("remote_path")
    parser.add_argument("local_path", type=Path)
    args = parser.parse_args()
    result = None
    last_error = None
    for _ in range(3):
        try:
            result = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", args.host,
                 f"base64 -w0 {args.remote_path}"],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            break
        except subprocess.CalledProcessError as exc:
            last_error = exc
            time.sleep(5)
    if result is None:
        raise last_error or RuntimeError("SSH download failed")
    data = base64.b64decode(result.stdout)
    if len(data) < 8 or data[:8] != b"\x89HDF\r\n\x1a\n":
        raise ValueError("Downloaded file does not have an HDF5 signature")
    args.local_path.parent.mkdir(parents=True, exist_ok=True)
    args.local_path.write_bytes(data)
    print(f"Wrote {args.local_path} ({len(data)} bytes)")
    print(f"SHA256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
