"""Key handling and integrity checks.

In deployment the keys come from the environment (a secret store / KMS); for the local sandbox they are
generated once and kept in files that are excluded from any shared copy of the results.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _file_key(path: str) -> bytes:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write(secrets.token_hex(32))
    with open(path) as fh:
        return fh.read().strip().encode()


def model_key() -> bytes:
    return os.environ.get("VERITAS_MODEL_KEY", "").encode() or _file_key(os.path.join(HERE, "models", ".model_key"))


def audit_key() -> bytes:
    return os.environ.get("VERITAS_AUDIT_KEY", "").encode() or _file_key(os.path.join(HERE, "results", ".audit_key"))


def sign_model(blob: str) -> str:
    return hmac.new(model_key(), blob.encode(), hashlib.sha256).hexdigest()


def load_verified_model(path: str) -> str:
    """Return the model JSON only if its HMAC signature verifies; a tampered model is refused."""
    with open(path) as fh:
        blob = fh.read()
    sig_path = path + ".sig"
    if not os.path.exists(sig_path):
        raise ValueError("model signature missing")
    with open(sig_path) as fh:
        sig = fh.read().strip()
    if not hmac.compare_digest(sign_model(blob), sig):
        raise ValueError("model signature does not match: file was modified after training")
    return blob


def verify_audit_log(path: str, key: bytes) -> tuple[bool, int, str]:
    """Walk the hash chain. Returns (ok, records checked, message)."""
    prev = "0" * 64
    n = 0
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            rec = json.loads(line)
            mac = rec.pop("mac", None)
            if rec.get("prev") != prev:
                return False, n, f"record {n}: chain broken (a record was deleted, inserted or reordered)"
            body = json.dumps(rec, sort_keys=True, default=str)
            if not mac or not hmac.compare_digest(hmac.new(key, body.encode(), hashlib.sha256).hexdigest(), mac):
                return False, n, f"record {n}: content altered (HMAC mismatch)"
            prev = hashlib.sha256(line.encode()).hexdigest()
    return True, n, f"all {n} records intact"
