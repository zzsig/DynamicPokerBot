"""The web server of the page. It only answers this computer."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from pokerbot.page.game import Game, Refused
from pokerbot.page.screen import page_state

PAGE = Path(__file__).with_name("play.html")
MAX_REQUEST = 10_000  # bytes


class Server(ThreadingHTTPServer):
    """Port 0 picks a free one."""

    def __init__(self, game: Game, port: int):
        super().__init__(("127.0.0.1", port), Handler)
        self.game = game
        self.lock = Lock()  # held while using the game
        # What the page can ask for, with the type of each argument.
        self.actions = {
            "/api/act": (game.act, {"hand": int, "step": int, "kind": str, "raise_to": int}),
            "/api/next": (game.next_hand, {"hand": int}),
            "/api/reveal": (game.reveal, {"hand": int}),
            "/api/new-game": (game.new_game, {"hand": int, "you": int, "bot": int}),
            "/api/flop-play": (game.set_flop_play, {"on": bool}),
            "/api/start-over": (game.start_over, {})}


class Handler(BaseHTTPRequestHandler):
    """Answers one request."""

    server: Server

    def do_GET(self):
        if not self._is_local():
            return
        if self.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif self.path == "/api/state":
            with self.server.lock:
                self._send_json(200, page_state(self.server.game))
        else:
            self._send_json(404, {"error": "There is nothing here"})

    def do_POST(self):
        if not self._is_local():
            return
        # Other websites cannot send this type without asking, and this server never agrees.
        if self.headers.get_content_type() != "application/json":
            return self._send_json(415, {"error": "Send JSON"})
        if self.path not in self.server.actions:
            return self._send_json(404, {"error": "There is nothing here"})
        action, types = self.server.actions[self.path]
        try:
            arguments = self._read_arguments(types)
        except ValueError:
            return self._send_json(400, {"error": "That request makes no sense"})
        with self.server.lock:
            try:
                action(**arguments)
                status, extra = 200, {}
            except Refused as error:
                status, extra = 409, {"error": str(error)}
            self._send_json(status, page_state(self.server.game) | extra)

    def _read_arguments(self, types: dict[str, type]) -> dict:
        size = int(self.headers.get("Content-Length", 0))
        if not 0 <= size <= MAX_REQUEST:
            raise ValueError("It is too long")
        arguments = json.loads(self.rfile.read(size))
        if type(arguments) is not dict or {
                name: type(value) for name, value in arguments.items()} != types:
            raise ValueError("The arguments don't fit")
        return arguments

    def _is_local(self) -> bool:
        """Refuse other names for this computer, which a hostile website could make up."""
        name = self.headers.get("Host", "").rsplit(":", 1)[0]
        if name in ("127.0.0.1", "localhost"):
            return True
        self._send_json(403, {"error": "Open this page as localhost"})
        return False

    def _send_json(self, status, content):
        self._send(status, "application/json", json.dumps(content).encode())

    def _send(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass
