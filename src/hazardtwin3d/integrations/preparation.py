"""Content-checked preparation caches; no model or simulation results are cached."""
import hashlib
import time
from pathlib import Path


def file_digest(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()


class FileDigests:
    """Short-lived batch cache; invalidate on inode, size, mtime or ctime changes."""
    def __init__(self):
        self.entries={}

    def __call__(self,path):
        path=Path(path).resolve()
        def identity():
            value=path.stat()
            return value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns
        before=identity()
        previous=self.entries.get(path)
        if previous is not None and previous[0]==before: return previous[1]
        digest=file_digest(path)
        # Coarse filesystem timestamps can hide two rapid same-size writes.
        # Only memoize settled files; fresh/actively written files are always read.
        if identity()==before and max(before[-2:]) < time.time_ns()-2_000_000_000:
            self.entries[path]=(before,digest)
        return digest
