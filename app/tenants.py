"""Local operator registry. No HTTP provisioning, raw API keys or client-selected paths."""
import argparse
import hashlib
import os
import re
import secrets
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "tenant-registry.sqlite"
STORAGE = ROOT / "storage" / "tenants"


@dataclass(frozen=True)
class Site:
    name: str
    digest: str = field(repr=False)
    limit: int = 8
    queue: int = 4

    root: Path = field(init=False)

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", self.name):
            raise ValueError("Invalid registry site name")
        object.__setattr__(self, "root", STORAGE / self.name)


_current = ContextVar("moodle_site")


def current() -> Site:
    # Missing context is a programming error. Never default to another site.
    return _current.get()


@contextmanager
def bind(site):
    token = _current.set(site)
    try:
        yield
    finally:
        _current.reset(token)


class TenantPool(ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):
        return super().submit(copy_context().run, fn, *args, **kwargs)


def fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest()


def sites(key=None):
    sql = "SELECT name,digest,capacity,queue FROM sites WHERE enabled=1"
    params = ()
    if key is not None:
        sql += " AND digest=?"
        params = (fingerprint(key),)
    with closing(sqlite3.connect(REGISTRY.as_uri() + "?mode=ro", uri=True)) as db:
        return [Site(*row) for row in db.execute(sql, params)]


def manage(action, name, output=None, limit=8, queue=4):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", name):
        raise ValueError("Use a lowercase site slug, at most 32 characters")
    if not (1 <= limit <= 64 and 1 <= queue <= 100):
        raise ValueError("Invalid concurrency or queue limit")
    if action not in ("create", "disable", "rotate", "enable", "limits"):
        raise ValueError("Unknown action")
    issue = action in ("create", "rotate")
    if issue != bool(output):
        raise ValueError("Only create and rotate require --out (new private file)")
    # Serialize writers. The web process only needs read access.
    with closing(sqlite3.connect(REGISTRY)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS sites (
            name TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, enabled INTEGER NOT NULL,
            capacity INTEGER NOT NULL, queue INTEGER NOT NULL)""")
        if issue:
            key = secrets.token_urlsafe(32)
            digest = fingerprint(key)
        if action == "create":
            db.execute("INSERT INTO sites VALUES (?,?,1,?,?)", (name, digest, limit, queue))
        else:
            if action == "rotate":
                result = db.execute("UPDATE sites SET digest=? WHERE name=?", (digest, name))
            elif action == "limits":
                result = db.execute("UPDATE sites SET capacity=?,queue=? WHERE name=?", (limit, queue, name))
            else:
                result = db.execute("UPDATE sites SET enabled=? WHERE name=?", (action == "enable", name))
            if not result.rowcount:
                raise ValueError("Unknown site")
        if issue:
            with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                f.write(key + "\n")
                f.flush()
                os.fsync(f.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "disable", "rotate", "enable", "limits"])
    parser.add_argument("name")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--queue", type=int, default=4)
    args = parser.parse_args()
    os.umask(0o027)
    try:
        manage(args.action, args.name, args.out, args.limit, args.queue)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(args.action, args.name)


if __name__ == "__main__":
    main()
