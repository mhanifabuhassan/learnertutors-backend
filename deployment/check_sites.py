"""Read-only localhost smoke check for a clean multi-tenant release.

Use the system Python from a protected operator directory. Arguments are paths
to private key files, never API key values. No credentials or bodies are logged.
"""
import argparse
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import stat


def require(ok, check):
    if not ok:
        raise SystemExit("FAIL " + check)
    print("PASS", check)


def check(path, code, key=None):
    conn = HTTPConnection("127.0.0.1", 8030, timeout=15)
    try:
        conn.request("GET", path, headers={"X-RAG-API-Key": key} if key else {})
        response = conn.getresponse()
        require(response.status == code, f"{path} HTTP {code}")
        return json.loads(response.read())
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=2)
    args = parser.parse_args()
    keys = []
    for path in args.files:
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
                and info.st_mode & 0o077 == 0, "operator-only file")
        keys.append(path.read_text().strip())
    require(keys[0] != keys[1] and all(len(k) >= 32 for k in keys), "distinct keys")
    require(check("/health", 200)["status"] == "ok", "health")
    require(check("/ready", 200) == {"status": "ready"}, "public readiness hides counts")
    route = "/api/v1/admin/config"
    check(route, 401)
    check(route, 401, "invalid")
    for key in keys:
        check(route, 200, key)
        require(check("/ready", 200, key) == {"status": "ready", "indexed_chunks": 0},
                "authenticated empty index")


if __name__ == "__main__":
    main()
