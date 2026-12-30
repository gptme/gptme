"""The small HTTP server that a browser sign-in returns to."""

import http.server
import socketserver


class LoopbackHTTPServer(http.server.HTTPServer):
    """An ``HTTPServer`` that listens without asking for the name of its address.

    ``http.server.HTTPServer`` looks that name up when it binds
    (``socket.getfqdn``). Nothing uses it, and on macOS the answer can take
    35 seconds, in which the browser does not open.
    """

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)
