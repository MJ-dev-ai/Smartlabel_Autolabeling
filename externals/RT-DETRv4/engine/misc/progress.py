"""Per-run progress output; never replace global stdout or stderr."""
import os
from pathlib import Path

from tqdm import tqdm


def append_line(path: str | Path | None, text: str) -> None:
    """Append one UTF-8 record, closing the file so dashboard readers see it."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")


class RunProgress(tqdm):
    """Save the final rendered line once, only for a fully completed progress bar."""

    def __init__(self, *args, console_file=None, screen=True, **kwargs):
        self.console_file = console_file
        self.screen = screen or os.environ.get("RTDETR_PROGRESS") == "1"
        self._last_line = None
        self._recorded = False
        super().__init__(*args, **kwargs)

    def display(self, msg=None, pos=None):
        self._last_line = str(self) if msg is None else msg
        if self.screen:
            return super().display(self._last_line, pos)
        return True

    def close(self):
        active = not self.disable
        super().close()
        if (active and not self._recorded and self.total is not None
                and self.total > 0 and self.n == self.total and self._last_line):
            self._recorded = True
            append_line(self.console_file, self._last_line)
