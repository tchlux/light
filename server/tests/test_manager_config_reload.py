"""CPU-only config reload checks on isolated loopback ports."""
import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manager", required=True, type=pathlib.Path)
parser.add_argument("--output", required=True, type=pathlib.Path)
args = parser.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
out = args.output.resolve()
out.mkdir(parents=True)
path = out / 'manager.json'
config = dict(host='127.0.0.1', port=18083, upstream_port=18084,
              engine=sys.executable,
              engine_arguments=[str(root / 'tests/manager_fake_engine.py'), '--port', '18084'],
              test_mode=True, config_check_ms=200,
              startup_ms=10000, stop_grace_ms=2000)

def save(value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value))
    # The reader can briefly hold a Windows handle during a check.
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(.02)
    temporary.replace(path)

def request(route, body=None):
    req = urllib.request.Request('http://127.0.0.1:18083' + route,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=12) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())

def wait(predicate, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            status = request('/manager/status')[1]
            if predicate(status):
                return status
        except OSError:
            pass
        time.sleep(.05)
    raise AssertionError('Timeout waiting for status')

save(config)
with (out / 'stdout.log').open('w') as log:
    manager = subprocess.Popen([str(args.manager.resolve()), '--config', str(path)],
                               stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        initial = wait(lambda s: s['state'] == 'unloaded')
        assert initial['config_reload']['idle_ms'] == 8 * 60 * 60 * 1000
        assert request('/v1/chat/completions', {})[0] == 503
        before = wait(lambda s: s['state'] == 'ready')
        with concurrent.futures.ThreadPoolExecutor() as pool:
            running = pool.submit(request, '/v1/chat/completions', {'delay': 3})
            wait(lambda s: s['active_requests'] > 0)
            config['idle_ms'] = 60000
            save(config)
            applied = wait(lambda s: s['config_reload']['idle_ms'] == 60000)
            assert applied['engine_pid'] == before['engine_pid']
            assert applied['generation'] == before['generation']
            assert applied['active_requests'] > 0
            assert running.result()[0] == 200

        for invalid in ('{', '[]', '{"idle_ms":-1}', '{"idle_ms":1.5}', '{"idle_ms":"100"}'):
            path.write_text(invalid)
            wait(lambda s: bool(s['config_reload']['error']))
            assert request('/manager/status')[1]['config_reload']['idle_ms'] == 60000
            save(config)
            wait(lambda s: not s['config_reload']['error'])
        path.unlink()
        wait(lambda s: bool(s['config_reload']['error']))
        save(config)
        wait(lambda s: not s['config_reload']['error'])

        config['port'] = 18085
        save(config)
        wait(lambda s: s['config_reload']['restart_required_fields'] == ['port'])
        config['port'] = 18083
        save(config)
        wait(lambda s: not s['config_reload']['restart_required_fields'])
        # An unchanged file must not trigger repeated reloads.
        prior = request('/manager/status')[1]['config_reload']['last_reload_ms']
        time.sleep(.7)
        assert request('/manager/status')[1]['config_reload']['last_reload_ms'] == prior

        config['idle_ms'] = 100
        save(config)
        wait(lambda s: s['state'] == 'unloaded')
        assert request('/manager/status')[1]['generation'] == before['generation']
        print('PASS: reload during work, invalid/missing files, recovery, restart fields, unchanged files, shorter idle unload')
    finally:
        if manager.poll() is None:
            try:
                request('/shutdown', {})
                manager.wait(timeout=12)
            except Exception:
                manager.kill()
                manager.wait()
print(out)
