import time


class FPSCounter:
    def __init__(self, smoothing=0.9):
        self._last = None
        self._fps = 0.0
        self.smoothing = smoothing

    def tick(self):
        now = time.time()
        if self._last is None:
            self._last = now
            return None
        dt = now - self._last
        self._last = now
        if dt == 0:
            return None
        inst_fps = 1.0 / dt
        if self._fps == 0.0:
            self._fps = inst_fps
        else:
            self._fps = self.smoothing * self._fps + (1 - self.smoothing) * inst_fps
        return self._fps

    def get(self):
        return self._fps
