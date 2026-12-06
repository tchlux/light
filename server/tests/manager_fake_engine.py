"""CPU-only engine fixture. Never imports a GPU library or model."""
import argparse, hashlib, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, required=True)
parser.add_argument('--delay', type=float, default=0)
parser.add_argument('--ignore-shutdown', action='store_true')
parser.add_argument('--gpu-demand', action='store_true')
args, startup_arguments = parser.parse_known_args()
time.sleep(args.delay)
count = 0
async_jobs = 0
dflash_mode = "auto"

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *_): pass
    def reply(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try: self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError): pass
    def do_GET(self):
        if self.path == '/health': self.reply({'status': 'ok', 'ready': True, 'startup_arguments':startup_arguments})
        elif self.path == '/gpu-demand': self.reply({'needed': args.gpu_demand})
        elif self.path == '/control/dflash': self.reply({'mode':dflash_mode})
        elif self.path == '/metrics': self.reply({'chat_requests': count, 'admitted':async_jobs})
        else: self.reply({'state': 'complete'})
    def do_DELETE(self): self.reply({'status': 'cancelled'})
    def do_POST(self):
        global count, async_jobs, dflash_mode
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        if self.path == '/shutdown':
            self.reply({'status': 'shutting_down'})
            if not args.ignore_shutdown: threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path == '/control/dflash':
            body = json.loads(data)
            if body.get('mode') not in ('auto', 'on', 'off'):
                self.reply({'error':{'code':'invalid_mode'}},400)
                return
            dflash_mode = body['mode']
            self.reply({'mode':dflash_mode},202)
            return
        count += 1
        body = json.loads(data)
        if body.get('error_status'):
            self.reply({'error': {'code': 'invalid_field', 'message': 'unsupported test field'}}, body['error_status'])
            return
        if body.get('async'):
            async_jobs += 1
            def finish():
                global async_jobs
                time.sleep(body.get('delay', 4)); async_jobs -= 1
            threading.Thread(target=finish,daemon=True).start()
            self.reply({'request_id':count,'status':'accepted'},202)
            return
        if body.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Connection', 'close')
            self.end_headers()
            try:
                if body.get('stream_error'):
                    failure = b'data: {"error":{"code":"inference_failed","message":"test failure"}}\n\ndata: [DONE]\n\n'
                    for offset in range(0, len(failure), 5):
                        self.wfile.write(failure[offset:offset+5]); self.wfile.flush()
                    self.close_connection = True
                    return
                for i in range(body.get('chunks', 3)):
                    self.wfile.write(f'data: {{"index":{i}}}\n\n'.encode()); self.wfile.flush()
                    time.sleep(body.get('delay', .02))
                self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError): pass
            self.close_connection = True
        else:
            time.sleep(body.get('delay', 0))
            self.reply({'ok': True, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})

server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
server.daemon_threads = True
server.serve_forever()
server.server_close()
