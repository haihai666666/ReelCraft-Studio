"""Run-scoped cancellation for the Agent and its media subprocesses."""

import subprocess
from contextvars import ContextVar
from threading import Event, Lock
from time import monotonic


class RunCancelled(Exception):
    """The user requested that this run stop."""


class RenderRun:
    def __init__(self, run_id: str, thread_id: str):
        self.id = run_id
        self.thread_id = thread_id
        self._cancelled = Event()
        self._lock = Lock()
        self._children = set()
        self._status = "running"
        self.finished_at = None

    def check(self):
        if self._cancelled.is_set():
            raise RunCancelled()

    def _snapshot(self):
        return {
            "run_id": self.id,
            "status": self._status,
            "media_processes": sum(p.poll() is None for p in self._children),
        }

    def snapshot(self):
        with self._lock:
            return self._snapshot()

    def cancel(self):
        with self._lock:
            if self.finished_at is None:
                self._status = "cancelling"
                self._cancelled.set()
                for process in self._children:
                    if process.poll() is None:
                        try:
                            process.kill()
                        except OSError:
                            # Keep reporting it as active until the worker reaps it.
                            pass
            return self._snapshot()

    def finish(self, status):
        with self._lock:
            self._status = "cancelled" if self._cancelled.is_set() else status
            self.finished_at = monotonic()
            return self._snapshot()

    def start_process(self, command, **options):
        with self._lock:
            self.check()
            process = subprocess.Popen(command, **options)
            self._children.add(process)
            return process

    def forget_process(self, process):
        with self._lock:
            self._children.discard(process)

    def publish(self, staged, destination):
        with self._lock:
            self.check()
            staged.replace(destination)


current_run: ContextVar[RenderRun | None] = ContextVar("current_render_run", default=None)


def check_cancelled():
    run = current_run.get()
    if run:
        run.check()


def publish_media(staged, destination):
    run = current_run.get()
    if run:
        run.publish(staged, destination)
    else:
        staged.replace(destination)


def run_media(command, *, capture_output=False, timeout=None, check=False, **options):
    """Like subprocess.run for the FFmpeg and FFprobe invocations in this project."""
    run = current_run.get()
    if run is None:
        return subprocess.run(
            command, capture_output=capture_output, timeout=timeout, check=check, **options
        )

    if capture_output:
        options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    options.setdefault("stdin", subprocess.DEVNULL)
    process = run.start_process(command, **options)
    try:
        with process:
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except BaseException:
                process.kill()
                process.communicate()
                raise
        run.check()
        result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        if check:
            result.check_returncode()
        return result
    finally:
        run.forget_process(process)
