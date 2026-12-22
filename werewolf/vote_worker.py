"""Isolated, opt-in, Linux villager vote transport.

Two reusable child processes at most per Agent process. Each child handles one
request at a time. The caller owns the deadline, not the remote provider.
No child is started by import or by disabled transport. Credentials never
enter argv, environment, filenames or diagnostics. The SDK's existing two retries are permitted only within the outer deadline.
"""
import atexit
import json
import logging
import math
import os
import queue
import re
import signal
import site
import subprocess
import sys
import threading
import time
from pathlib import Path

_LOG = logging.getLogger("pku_agent")
_MAX_FRAME = 2 * 1024 * 1024
_ENV_NAMES = {
    "PATH", "HOME", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
}


# Internal parent-to-child flag, not a public configuration option. The
# allowlisted environment below never inherits it from an external caller.
_USER_SITE_KEY = "_WEREWOLF_WORKER_USER_SITE"
_STARTUP_STAGES = {"parent_death", "user_site", "httpx_import", "openai_import"}


def _active_user_site():
    """Return only Python's own active user installation directory.

    Ordinary non-root pip installs are visible to the service, but -I excludes
    this directory. Never propagate arbitrary PYTHONPATH, cwd or sys.path.
    """
    if site.ENABLE_USER_SITE is not True:
        return None
    try:
        raw = site.getusersitepackages()
        if not isinstance(raw, str) or not os.path.isabs(raw):
            return None
        path = Path(raw).resolve(strict=True)
        if path.is_dir() and any(
                isinstance(p, str) and os.path.isabs(p)
                and Path(p).resolve() == path for p in sys.path):
            return str(path)
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def _restore_user_site():
    """Restore exactly the parent-approved, child's standard user site.

    Do not run site.addsitedir, .pth files, usercustomize or PYTHONPATH.
    Preserve stdlib precedence and the usual user-before-global package order.
    Reject mismatched/custom paths rather than broadening child imports.
    """
    approved = os.environ.pop(_USER_SITE_KEY, None)
    if approved is None:
        return False
    if (not sys.flags.isolated or os.getuid() != os.geteuid()
            or os.getgid() != os.getegid()):
        raise RuntimeError("unsafe user-site context")
    raw = site.getusersitepackages()
    if not isinstance(raw, str) or not os.path.isabs(raw):
        raise RuntimeError("invalid standard user site")
    path = Path(raw).resolve(strict=True)
    if (not path.is_dir() or not os.path.isabs(approved)
            or Path(approved).resolve(strict=True) != path):
        raise RuntimeError("parent/child user site mismatch")
    if path in (Path.cwd().resolve(), Path(__file__).resolve().parent):
        raise RuntimeError("unexpected project path")
    if any(isinstance(p, str) and os.path.isabs(p)
           and Path(p).resolve() == path for p in sys.path):
        return True
    global_sites = {Path(p).resolve() for p in site.getsitepackages()}
    index = next((i for i, p in enumerate(sys.path)
                  if isinstance(p, str) and os.path.isabs(p)
                  and Path(p).resolve() in global_sites), len(sys.path))
    sys.path.insert(index, str(path))
    return True


def _safe_label(value, default="unknown"):
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.+!-]{1,64}", value):
        return value
    return default


def _dependency_site(module):
    try:
        root = Path(site.getusersitepackages()).resolve()
        f = Path(module.__file__).resolve()
        return "user" if root in f.parents else "non_user"
    except (AttributeError, TypeError, OSError, ValueError, RuntimeError):
        return "unknown"


def _frame(value):
    data = json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if len(data) + 1 > _MAX_FRAME:
        raise ValueError("oversized vote protocol frame")
    return data + b"\n"


def _read(stream):
    line = stream.readline(_MAX_FRAME + 1)
    if not line or len(line) > _MAX_FRAME or not line.endswith(b"\n"):
        raise EOFError("incomplete vote protocol frame")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("invalid vote protocol frame")
    return value


def _install_parent_death(expected_parent):
    # Set before importing OpenAI or making any request. Check the race between
    # process creation and prctl; a dead parent must not leave a live child.
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "parent death protection failed")
    if os.getppid() != expected_parent:
        os._exit(1)


def _child_main(expected_parent):
    # Reserve stdout solely for our protocol, even if a dependency prints.
    out = sys.stdout.buffer
    sys.stdout = sys.stderr
    stage = "parent_death"
    try:
        _install_parent_death(expected_parent)
        stage = "user_site"
        restored = _restore_user_site()
        stage = "httpx_import"
        import httpx
        stage = "openai_import"
        from openai import OpenAI
        boot = {"user_site_restored": restored,
                "httpx_site": _dependency_site(httpx),
                "openai_site": _dependency_site(sys.modules.get("openai")),
                "httpx_version": _safe_label(getattr(httpx, "__version__", None)),
                "openai_version": _safe_label(getattr(sys.modules.get("openai"), "__version__", None))}
    except Exception as exc:
        # Startup failure occurs before a model request is read. Report only
        # bounded metadata, never traceback, dependency path or exception text.
        errnum = getattr(exc, "errno", None)
        missing = getattr(exc, "name", None) if isinstance(exc, ModuleNotFoundError) else None
        try:
            out.write(_frame({"status": "startup_error", "stage": stage,
                              "error_kind": _safe_label(type(exc).__name__),
                              "errno": errnum if type(errnum) is int else None,
                              "missing_module": _safe_label(missing)}))
            out.flush()
        except (OSError, ValueError):
            pass
        return

    client = None
    key = None
    try:
        while True:
            try:
                req = _read(sys.stdin.buffer)
            except EOFError:
                break
            rid = req["id"]
            response = {"id": rid, "answer": None}
            if req.get("kind") == "ping":
                out.write(_frame({"id":rid,"status":"ok","answer":"ready","boot":boot}))
                out.flush()
                del req, response
                continue
            try:
                # time.monotonic uses the same clock for processes on Linux.
                remaining = req["deadline"] - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                # Preserve the SDK request's content and model fields. Create
                # a new connection pool if credential or endpoint changes.
                current = (req["api_key"], req["base_url"])
                if current != key:
                    if client is not None:
                        client.close()
                        client = None
                    key = None
                    http = httpx.Client(follow_redirects=False)
                    try:
                        client = OpenAI(api_key=current[0], base_url=current[1],
                                        max_retries=2, http_client=http)
                    except Exception:
                        http.close()
                        raise
                    key = current
                remaining = req["deadline"] - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                result = client.chat.completions.create(
                    model=req["model"],
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": req["prompt"]},
                    ],
                    temperature=0, timeout=remaining,
                )
                text = result.choices[0].message.content
                if isinstance(text, str):
                    response["answer"] = text
                response["status"] = "ok"
                del result, text
            except Exception as exc:
                # Exception messages and provider bodies can include secrets.
                response["status"] = "error"
                response["error_kind"] = type(exc).__name__
            try:
                out.write(_frame(response))
                out.flush()
            except (ValueError, BrokenPipeError, OSError):
                break
            # Drop references to individual prompts/responses between requests.
            del req, response
    finally:
        if client is not None:
            client.close()


class _Slot:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.io = None
        self.retired = False
        self.ready = False
        self.jobs = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.owner = threading.Thread(target=self._serve, daemon=True,
                                      name="vote-worker-owner")
        self.owner.start()

    def submit(self, request, program):
        job = {"request": request, "program": program,
               "done": threading.Event(), "answer": None,
               "received_at": None}
        self.jobs.put_nowait(job)
        return job

    def _serve(self):
        # Linux PDEATHSIG is tied to the creating thread, not just its process.
        # All Popen calls therefore belong to this long-lived owner thread,
        # never to an individual Agent request thread.
        try:
            while True:
                job = self.jobs.get()
                if job is None:
                    break
                try:
                    if not self.stop.is_set():
                        job["answer"] = self._call(job["request"], job["program"], job)
                except Exception as exc:
                    _LOG.warning("[VOTE-WORKER-FAIL] kind=%s", type(exc).__name__)
                    self._dispose()
                finally:
                    # If kill/reap fails at the OS boundary, retain this
                    # request's existing Agent admission until cleanup really
                    # completes. The HTTP caller has its own outer timeout.
                    # Never allow another live vendor worker to replace one
                    # that is merely marked retired.
                    while self.retired:
                        if self._dispose():
                            break
                        time.sleep(0.10)
                    job["done"].set()
                del job
                if self.stop.is_set():
                    break
        finally:
            self._dispose()

    def shutdown(self):
        self.stop.set()
        # Wake blocked pipe IO if a request is active. Only the owner closes
        # streams, joins IO and reaps the process.
        p = self.proc
        if p is not None:
            try:
                if p.poll() is None:
                    p.kill()
            except OSError:
                pass
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            pass
        self.owner.join(timeout=1.5)
        return not self.owner.is_alive()

    def _dispose(self):
        """Never make a slot available for a new child until the old child and
        its pipe I/O have actually finished. A stuck OS reap fails closed."""
        self.ready = False
        p = self.proc
        if p is not None:
            try:
                if p.poll() is None:
                    p.kill()
                p.wait(timeout=0.5)
            except (OSError, subprocess.TimeoutExpired):
                self.retired = True
                return False
        if self.io is not None:
            self.io.join(timeout=0.25)
            if self.io.is_alive():
                self.retired = True
                return False
        if p is not None:
            for stream in (p.stdin, p.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        self.proc = None
        self.io = None
        self.retired = False
        return True

    def _ensure(self, program):
        if self.retired or (self.proc is not None and self.proc.poll() is not None):
            if not self._dispose():
                return False
        if self.proc is None:
            env = {k: v for k, v in os.environ.items()
                   if k in _ENV_NAMES or k.startswith("LC_")}
            user_site = _active_user_site()
            if user_site is not None:
                env[_USER_SITE_KEY] = user_site
            _LOG.info("[VOTE-WORKER-BOOT-PARENT] user_site_forwarded=%s openai_site=%s httpx_site=%s",
                      user_site is not None, _dependency_site(sys.modules.get("openai")),
                      _dependency_site(sys.modules.get("httpx")))
            self.proc = subprocess.Popen(
                [sys.executable, "-I", "-u", str(program), str(os.getpid())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, env=env, close_fds=True,
                cwd=str(program.parent),
            )
        return True

    def _call(self, request, program, job=None):
        frame = _frame(request)  # Reject oversized input before spawning.
        deadline = request["deadline"]
        if self.stop.is_set() or time.monotonic() >= deadline or not self._ensure(program):
            return None
        if self.stop.is_set() or time.monotonic() >= deadline:
            self._dispose()
            return None
        p = self.proc
        result = queue.Queue(maxsize=1)

        def io():
            try:
                # Buffered pipes handle partial writes; the parent can kill
                # the child even if write or read is blocked in this thread.
                try:
                    p.stdin.write(frame)
                    p.stdin.flush()
                except BrokenPipeError:
                    # An import failure can close stdin before the first
                    # ping. Its sanitized startup frame may still be readable.
                    pass
                reply = _read(p.stdout)
                # Record the first complete protocol frame, not the later
                # thread join, cleanup, or HTTP waiter wakeup time.
                received_at = time.monotonic()
                result.put((True, reply, received_at))
            except Exception:
                result.put((False, None, None))

        self.io = threading.Thread(target=io, daemon=True, name="vote-worker-io")
        try:
            self.io.start()
        except RuntimeError:
            self.io = None
            self._dispose()
            raise
        try:
            ok, reply, received_at = result.get(
                timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            # A response could have been timestamped before the deadline,
            # then queued just as the waiter timed out. Recover only a frame
            # already available now; the timestamp gate below remains strict.
            try:
                ok, reply, received_at = result.get_nowait()
            except queue.Empty:
                self._dispose()
                return None
        # Queue.put precedes thread return. A temporarily unscheduled I/O
        # thread must not invalidate a frame recorded before the deadline.
        # The admission slot stays held during this bounded cleanup wait.
        self.io.join(timeout=0.25)
        if self.io.is_alive() or received_at is None or received_at >= deadline:
            self._dispose()
            return None
        self.io = None
        if not ok:
            _LOG.warning("[VOTE-WORKER-BOOT-IO] returncode=%s", p.poll())
            self._dispose()
            return None
        if reply.get("status") == "startup_error":
            stage = reply.get("stage")
            errnum = reply.get("errno")
            _LOG.warning("[VOTE-WORKER-BOOT-FAIL] stage=%s kind=%s errno=%s missing_module=%s",
                         stage if isinstance(stage, str) and stage in _STARTUP_STAGES else "unknown",
                         _safe_label(reply.get("error_kind")),
                         errnum if type(errnum) is int else None,
                         _safe_label(reply.get("missing_module")))
            self._dispose()
            return None
        if reply.get("id") != request["id"] or reply.get("status") not in ("ok", "error"):
            self._dispose()
            return None
        if reply["status"] == "error":
            self._dispose()
            return None
        answer = reply.get("answer")
        if answer is not None and not isinstance(answer, str):
            self._dispose()
            return None
        self.ready = True
        if job is not None:
            # Published only after checking id, status, type and I/O join.
            # The admission lock remains owned until job["done"] is set.
            job["received_at"] = received_at
        if request.get("kind") == "ping" and answer == "ready":
            boot = reply.get("boot")
            if isinstance(boot, dict):
                _LOG.info("[VOTE-WORKER-BOOT-READY] user_site_restored=%s httpx_site=%s openai_site=%s httpx=%s openai=%s",
                          boot.get("user_site_restored") is True,
                          _safe_label(boot.get("httpx_site")), _safe_label(boot.get("openai_site")),
                          _safe_label(boot.get("httpx_version")), _safe_label(boot.get("openai_version")))
        return answer


class VoteWorkerPool:
    """Only called inside existing role/process admission gates."""
    def __init__(self, *, program=None):
        if not sys.platform.startswith("linux"):
            raise RuntimeError("isolated vote workers require Linux")
        self._program = Path(program or __file__).resolve()
        self._slots = []
        try:
            for _ in range(2):
                self._slots.append(_Slot())
        except Exception:
            for slot in self._slots:
                slot.shutdown()
            raise
        self._seq = 0
        self._state = threading.Lock()
        self._closed = False
        atexit.register(self.close)

    def complete(self, prompt, *, model, base_url, api_key, deadline):
        if (not isinstance(prompt, str) or not api_key or
                not isinstance(deadline, (int, float)) or not math.isfinite(deadline)):
            return None
        with self._state:
            if self._closed or deadline <= time.monotonic():
                return None
            # A slot may still say ready after its child has crashed.
            # Prefer a genuinely live warm child to avoid a cold SDK import.
            ordered = sorted(
                self._slots,
                key=lambda s: not (s.ready and s.proc is not None
                                   and s.proc.poll() is None))
            slot = next((s for s in ordered if s.lock.acquire(blocking=False)), None)
            if slot is None:
                return None
            self._seq += 1
            try:
                job = slot.submit({"id": self._seq, "prompt": prompt,
                                   "model": model, "base_url": base_url,
                                   "api_key": api_key, "deadline": deadline},
                                  self._program)
            except Exception:
                slot.lock.release()
                raise
        try:
            # The Agent's existing outer deadline controls the HTTP response.
            # Keep its live-worker admission slot occupied until actual child
            # cleanup is complete; do not falsely announce available capacity.
            job["done"].wait()
            # OS cleanup or scheduler delay may finish after the deadline;
            # only a validated reply received before the deadline is usable.
            received_at = job.get("received_at")
            return (job["answer"] if received_at is not None
                    and received_at < deadline else None)
        finally:
            slot.lock.release()

    def warm(self, seconds=6.0):
        """Import SDK in both children without credentials or model requests.
        Called at service startup, not inside a ballot.
        """
        deadline = time.monotonic() + seconds
        jobs = []
        with self._state:
            if self._closed:
                return 0
            for slot in self._slots:
                if not slot.lock.acquire(blocking=False):
                    continue
                try:
                    self._seq += 1
                    job = slot.submit({"id": self._seq, "kind": "ping",
                                       "deadline": deadline}, self._program)
                    jobs.append((slot, job))
                except Exception:
                    slot.lock.release()
        ready = 0
        for slot, job in jobs:
            remaining = max(0.0, deadline - time.monotonic())
            if not job["done"].wait(remaining):
                # A child that stalls during import/handshake must not leave
                # FastAPI startup waiting on asyncio.to_thread forever. Kill
                # it, but transfer lock release to a reaper that waits for the
                # owner to finish process/pipe cleanup. Admission stays closed
                # until cleanup is real, not merely requested.
                p = slot.proc
                if p is not None:
                    try:
                        if p.poll() is None:
                            p.kill()
                    except OSError:
                        pass
                def release_after_reap(s=slot, j=job):
                    j["done"].wait()
                    s.lock.release()
                threading.Thread(target=release_after_reap, daemon=True,
                                 name="vote-worker-warm-reaper").start()
                continue
            try:
                ready += int(job["answer"] == "ready")
            finally:
                slot.lock.release()
        return ready

    def close(self):
        with self._state:
            self._closed = True
        outcomes = [slot.shutdown() for slot in self._slots]
        closed = all(outcomes)
        if closed:
            atexit.unregister(self.close)
        return closed


if __name__ == "__main__":
    _child_main(int(sys.argv[1]))
