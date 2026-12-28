"""Local CLI path policy. The checkout and its model artifacts must be trusted."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_path(value, *allowed_roots, root=ROOT):
    """Accept only paths inside named checkout directories, without symlinks.

    Paths are relative to the checkout (absolute paths within it also work).
    This guards against accidental or injected CLI traversal; it does not
    sandbox a hostile user who can concurrently modify the checkout.
    """
    root = root.resolve()
    path = Path(value)
    if ".." in path.parts:
        raise ValueError("Parent-directory traversal is not allowed.")
    candidate = path if path.is_absolute() else root / path
    if not candidate.is_relative_to(root):
        raise ValueError("Path must be inside the project.")
    relative = candidate.relative_to(root)
    if not relative.parts or relative.parts[0] not in allowed_roots:
        raise ValueError("Path must be under " + ", ".join(allowed_roots))
    current = root
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("Symbolic links are not allowed in CLI paths.")
    resolved = candidate.resolve()
    if not any(resolved.is_relative_to(root / name) for name in allowed_roots):
        raise ValueError("Path escapes its allowed directory.")
    return resolved
