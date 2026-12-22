"""Check that an audit log has not been edited, truncated in the middle, or reordered.

  py -3.15 verify_audit.py results/audit_log_<seed>.jsonl
"""
import sys

from veritas.security import audit_key, verify_audit_log

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ok, n, msg = verify_audit_log(sys.argv[1], audit_key())
    print(("OK: " if ok else "TAMPERED: ") + msg)
    sys.exit(0 if ok else 1)
