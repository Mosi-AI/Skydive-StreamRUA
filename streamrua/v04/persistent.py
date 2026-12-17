"""One reusable HTTP connection per simulation provider. No request retries."""

from __future__ import annotations

import http.client
import io
import select
import socket
import threading
import time
from contextlib import contextmanager, suppress

from ..bench.sse import _POLL, SSE, _Failure


class _Borrowed(io.BufferedIOBase):
    """The SSE decoder owns this view. The HTTP client owns the response.

    The stream can reach [DONE] just before HTTP's last empty chunk. Closing
    the decoder must not drop that framing data before we attempt reuse.
    """

    def __init__(self, response):
        self._response = response
        self.headers = response.headers
        self.status = response.status

    def readable(self):
        return True

    def read1(self, size=-1):
        return self._response.read1(size)


class Persistent(SSE):
    """Keep a successfully drained, idle socket, never an unfinished turn.

    Socket reuse is independent of inference history. A prior reply cannot
    provide context for the next request. All turns contain their own inputs.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.metadata.update(keep_alive=True)
        self._idle = None
        self._put_at = 0.0
        self._guard = threading.Lock()

    def close(self):
        super().close()
        with self._guard:
            if self._idle:
                self._idle.close()
                self._idle = None

    def _take(self):
        with self._guard:
            previous, self._idle = self._idle, None
        if previous:
            sock = previous.sock
            try:
                if (
                    sock is not None
                    and time.monotonic() - self._put_at < 15
                    and not (hasattr(sock, "pending") and sock.pending())
                    and not any(select.select([sock], [], [sock], 0))
                ):
                    sock.settimeout(self.timeout)
                    return previous
            except (OSError, ValueError):
                pass
            previous.close()
        scheme, host, port, _ = self._endpoint
        client = (
            http.client.HTTPSConnection
            if scheme == "https"
            else http.client.HTTPConnection
        )
        return client(host, port, timeout=self.timeout)

    def _put(self, connection):
        with self._guard:
            if not self._closed.is_set() and connection.sock:
                self._idle = connection
                self._put_at = time.monotonic()
            else:
                connection.close()

    @contextmanager
    def _request(self, body, headers, stopped):
        conn = self._take()
        conn.set_debuglevel(0)
        conn.auto_open = False
        connected = threading.Event()
        claimed = threading.Event()
        done = threading.Event()
        reused = conn.sock is not None
        self.turn.update(connection_reused=reused, kept_alive=False)
        start = time.monotonic_ns()

        def watch():
            try:
                if stopped():
                    return
                if not reused:
                    conn.connect()
                wire = conn.sock
                if done.is_set() or stopped() or wire is None:
                    return
                connected.set()
                while not done.wait(_POLL):
                    if stopped():
                        with suppress(OSError):
                            wire.shutdown(socket.SHUT_RDWR)
                        return
            except Exception:  # noqa: BLE001 - transport errors may include private details
                return
            finally:
                if not claimed.is_set():
                    conn.close()
                    connected.set()

        worker = threading.Thread(target=watch, name="v04-http", daemon=True)
        worker.start()
        clean = False
        try:
            while not connected.wait(_POLL):
                if stopped():
                    raise _Failure("Interrupted connection")
            if stopped() or conn.sock is None:
                raise _Failure("No reusable connection")
            claimed.set()
            self.turn["connect_ms"] = round((time.monotonic_ns() - start) / 1e6, 3)
            conn.request(
                "POST", self._endpoint[3], body, dict(headers, Connection="keep-alive")
            )
            with conn.getresponse() as response:
                self.turn["headers_ms"] = round((time.monotonic_ns() - start) / 1e6, 3)
                yield _Borrowed(response)
                if (
                    self.turn["deltas"]
                    and not stopped()
                    and conn.sock
                    and not response.will_close
                ):
                    # Bound cleanup. Never replay a POST after a dropped socket.
                    # If only the SSE terminator arrived, retire this connection.
                    try:
                        conn.sock.settimeout(min(0.1, self.timeout))
                        clean = not response.read(1) and response.isclosed()
                    except (OSError, http.client.HTTPException):
                        clean = False
        finally:
            done.set()
            if connected.is_set():
                worker.join()
            if claimed.is_set():
                if clean and not stopped() and conn.sock is not None:
                    self._put(conn)
                    self.turn["kept_alive"] = True
                else:
                    conn.close()
            # A late DNS or TLS handshake closes itself in watch(), without
            # ever being allowed to issue a POST.
