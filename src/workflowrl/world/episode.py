"""Episodes: every task attempt starts from a clean copy of a built world.

The write tools (send_email, book_meeting, ...) change the world file. If two episodes shared one
file, the second would see the first one's emails and meetings. So we build a world once (slow-ish)
and copy the file for each episode (fast: it is a small SQLite file).
"""

import shutil
from pathlib import Path


def fresh_world_copy(src_db: str | Path, dst_path: str | Path) -> Path:
    """Copy the world file `src_db` to `dst_path` (overwriting it) and return the new path.

    The source file is never opened for writing, so it stays a clean starting point.
    """
    dst_path = Path(dst_path)
    shutil.copyfile(src_db, dst_path)
    return dst_path
