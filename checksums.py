"""One local file digest, shared by training and verification."""

from hashlib import file_digest


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
