"""Rerun the driver and confirm every file the driver writes in outputs/P2/ comes back byte for byte."""
import contextlib
import hashlib
import io

import p2_run


def digests() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(p2_run.OUT.iterdir()) if p.is_file()}


before = digests()
with contextlib.redirect_stdout(io.StringIO()):
    p2_run.main()
after = digests()
for name in sorted(set(before) | set(after)):
    print(f"{name}: {'identical' if before.get(name) == after.get(name) else 'DIFFERS'}")
