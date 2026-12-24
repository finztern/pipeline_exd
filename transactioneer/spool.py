"""Дисковый буфер неотправленных загрузок: один файл = один чанк, одна строка = один элемент (готовый JSON)."""
import itertools
import logging
import os

log = logging.getLogger("spool")


class Spool:
    def __init__(self, path: str, max_bytes: int):
        self.path = path
        self.max_bytes = max_bytes
        self.enabled = bool(path) and max_bytes > 0
        self.evicted = 0
        self._seq = itertools.count()
        if self.enabled:
            try:
                os.makedirs(path, exist_ok=True)
            except OSError as e:
                log.error(f"спул выключен, каталог {path} недоступен: {e}")
                self.enabled = False

    def files(self) -> list:
        """Полные пути, старые первыми (имя начинается со времени создания)."""
        if not self.enabled:
            return []
        try:
            return [os.path.join(self.path, n) for n in sorted(os.listdir(self.path)) if n.endswith(".jsonl")]
        except OSError:
            return []

    def save(self, lines: list, stamp: int) -> bool:
        if not self.enabled or not lines:
            return False
        name = os.path.join(self.path, f"{stamp:020d}-{os.getpid()}-{next(self._seq)}.jsonl")
        try:
            with open(name + ".tmp", "wb") as f:
                f.write(b"\n".join(lines))
            os.replace(name + ".tmp", name)            # атомарно: недописанных файлов не бывает
        except OSError as e:
            log.error(f"не удалось записать в спул: {e}")
            return False
        self._prune()
        return True

    def _prune(self):
        sized = []
        for p in self.files():
            try:
                sized.append((p, os.path.getsize(p)))
            except OSError:
                pass
        total = sum(s for _, s in sized)
        for p, s in sized:
            if total <= self.max_bytes:
                break
            self.remove(p)
            self.evicted += 1
            total -= s

    def load(self, path: str) -> list:
        try:
            with open(path, "rb") as f:
                return f.read().splitlines()
        except OSError:
            return []

    def remove(self, path: str):
        try:
            os.remove(path)
        except OSError:
            pass
