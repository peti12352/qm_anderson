#!/usr/bin/env python3
"""Pull an arbitrary remote file over SSH using base64 with retries."""
from __future__ import annotations

import argparse
import base64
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
    for _ in range(5):
        try:
            result = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                 args.host, f"base64 -w0 {args.remote_path}"],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=300,
            )
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_error = exc
            time.sleep(5)
    if result is None:
        raise last_error or RuntimeError("SSH download failed")
    data = base64.b64decode(result.stdout)
    args.local_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.local_path.with_suffix(args.local_path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(args.local_path)
    print(f"Wrote {args.local_path} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
