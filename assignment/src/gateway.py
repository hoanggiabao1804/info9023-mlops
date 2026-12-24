"""Expose the local API while keeping the model server on an internal network."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

UPSTREAM = 'http://vllm:8000'


class Gateway(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def forward(self):
        if self.path != '/health' and not self.path.startswith('/v1/'):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            self.send_error(400, 'Invalid Content-Length')
            return
        if length < 0 or length > 1024 * 1024:
            self.send_error(413, 'Request exceeds 1 MiB')
            return
        body = self.rfile.read(length) if length else b''
        headers = {key: self.headers[key] for key in ('Authorization', 'Content-Type', 'Accept')
                   if key in self.headers}
        headers['Accept-Encoding'] = 'identity'
        sent_headers = False
        try:
            with httpx.Client(timeout=180, trust_env=False) as client:
                with client.stream(self.command, UPSTREAM + self.path,
                                   headers=headers, content=body) as response:
                    self.send_response(response.status_code)
                    self.send_header('Content-Type', response.headers.get('content-type', 'application/json'))
                    # Close-delimited responses support SSE without buffering the full answer.
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    sent_headers = True
                    self.close_connection = True
                    for chunk in response.iter_raw():
                        self.wfile.write(chunk)
                        self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except httpx.HTTPError:
            if not sent_headers:
                self.send_error(502, 'Model server is unavailable')
            self.close_connection = True

    do_GET = forward
    do_POST = forward


if __name__ == '__main__':
    ThreadingHTTPServer(('0.0.0.0', 8000), Gateway).serve_forever()
