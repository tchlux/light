"""Validate runtime mode changes on a ready, otherwise idle Light manager.

Uses real GPU inference. No service restart, configuration write, or model load.
"""
import argparse
import concurrent.futures
from http.client import HTTPConnection
import json
import pathlib
import threading
import time

parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, default=8187)
parser.add_argument('--backend-port', type=int, default=8188)
parser.add_argument('--output', required=True)
args = parser.parse_args()
evidence = []
job_ids = []


def http(path, body=None, method=None, backend=False):
    conn = HTTPConnection('127.0.0.1', args.backend_port if backend else args.port, timeout=120)
    try:
        conn.request(method or ('POST' if body is not None else 'GET'), path,
                     None if body is None else json.dumps(body), {'Content-Type': 'application/json'})
        res = conn.getresponse()
        return res.status, json.loads(res.read())
    finally:
        conn.close()


def check(name, condition, detail=None):
    assert condition, (name, detail)
    evidence.append({'check': name, 'detail': detail})
    print(name, flush=True)


def until(read, predicate, timeout=120):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = read()
        if predicate(value):
            return value
        time.sleep(.02)
    raise AssertionError(('timeout', value))


def mode(value):
    code, result = http('/manager/dflash', {'mode': value})
    assert code == 202, result
    return result


def dflash():
    code, result = http('/manager/dflash')
    assert code == 200, result
    return result


def submit(maximum):
    body = {'prompt': 'The integers from 1 to 1000, one per line:\n1\n2\n3\n',
            'max_generated_tokens': maximum, 'total_context_tokens': 2048,
            'ignore_eos': True, 'wait': False}
    code, result = http('/v1/generate', body)
    assert code in (200, 202), result
    job_ids.append(result['request_id'])
    return result['request_id']


def job(request_id):
    code, result = http(f'/v1/requests/{request_id}')
    assert code == 200, result
    return result


def finish(request_id, count):
    result = until(lambda: job(request_id), lambda r: r['status'] == 'completed')
    check('completion preserves token count', len(result['generated_tokens']) == count,
          {'id': request_id, 'count': len(result['generated_tokens'])})
    return result


def metrics():
    code, result = http('/metrics', backend=True)
    assert code == 200, result
    return result


def stream(first):
    conn = HTTPConnection('127.0.0.1', args.port, timeout=120)
    try:
        body = {'model': 'Qwen3.8-27B', 'messages': [{'role': 'user', 'content':
                'Print the integers from 1 to 1000, one per line. Output only numbers.'}],
                'max_completion_tokens': 256, 'temperature': 0, 'stream': True,
                'stream_options': {'include_usage': True}, 'reasoning_effort': 'none'}
        conn.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
        res = conn.getresponse()
        assert res.status == 200, res.read()
        chunks, usage, done, finish_reason = [], None, False, None
        for line in res:
            if not line.startswith(b'data: '):
                continue
            data = line[6:].strip()
            if data == b'[DONE]':
                done = True
                break
            item = json.loads(data)
            assert 'error' not in item, item
            if item.get('usage'):
                usage = item['usage']
            for choice in item.get('choices', []):
                content = choice.get('delta', {}).get('content', '')
                if content:
                    chunks.append(content)
                    first.set()
                finish_reason = choice.get('finish_reason') or finish_reason
        return {'done': done, 'usage': usage, 'finish': finish_reason,
                'text': ''.join(chunks), 'chunks': len(chunks)}
    finally:
        conn.close()


original = dflash()['mode']
try:
    start = http('/manager/status')[1]
    check('draft loaded', dflash()['loaded'])
    mode('auto')
    until(dflash, lambda r: r['enabled'])
    check('invalid control rejected', http('/manager/dflash', {'mode': 'bad'})[0] == 400)
    # Four WAITING jobs must not disable DFlash; the fifth must disable it.
    active = submit(1024)
    until(lambda: job(active), lambda r: r['status'] == 'decoding')
    waiting = [submit(128) for _ in range(4)]
    m = until(metrics, lambda r: r['runnable_queue_depth'] == 4)
    check('four queued retains DFlash', dflash()['enabled'], m['runnable_queue_depth'])
    waiting.append(submit(128))
    disabled = until(dflash, lambda r: not r['enabled'])
    check('fifth queued disables DFlash', disabled['mode'] == 'auto', disabled)
    m = until(metrics, lambda r: r['admitted'] > 1)
    check('regular mode admits multiple requests', m['admitted'] > 1, m['admitted'])
    check('regular arithmetic restored', dflash()['block_mmq_policy'] == 'compensated')
    switched_result = finish(active, 1024)
    for request_id in waiting:
        finish(request_id, 128)
    until(dflash, lambda r: r['enabled'])
    check('auto returns to DFlash after drain', dflash()['enabled'])
    m = metrics()
    check('batched GPU decode executed', any(int(n) > 1 and cohort['steps']
          for n, cohort in m['cohorts'].items()), m['cohorts'])
    mode('off')
    until(dflash, lambda r: not r['enabled'])
    reference = finish(submit(256), 256)
    check('switched greedy prefix matches regular reference',
          switched_result['generated_tokens'][:256] == reference['generated_tokens'])
    # Explicit ON drains existing ordinary requests and defers new admissions.
    mode('off')
    until(dflash, lambda r: not r['enabled'])
    running = [submit(384) for _ in range(2)]
    until(metrics, lambda r: r['admitted'] == 2)
    requested = mode('on')
    check('on reports pending while regular work drains', requested['pending'], requested)
    deferred = submit(64)
    check('on defers queued work until drain', job(deferred)['status'] == 'waiting')
    for request_id in running:
        finish(request_id, 384)
    finish(deferred, 64)
    until(dflash, lambda r: r['enabled'])
    # Disable at a committed speculative boundary with an SSE connection open.
    first = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(stream, first)
        assert first.wait(30), 'stream did not emit content'
        mode('off')
        until(dflash, lambda r: not r['enabled'])
        result = result.result(timeout=120)
    check('stream survives mode change', result['done'] and result['finish'] == 'length' and
          result['usage']['completion_tokens'] == 256, result)
    mode('auto')
    until(dflash, lambda r: r['enabled'])
    end = http('/manager/status')[1]
    check('backend process and generation unchanged',
          (start['engine_pid'], start['generation']) == (end['engine_pid'], end['generation']))
    check('no inference failures', http('/health', backend=True)[1]['consecutive_inference_failures'] == 0)
finally:
    for request_id in job_ids:
        try:
            if job(request_id)['status'] != 'completed':
                http(f'/v1/requests/{request_id}', method='DELETE')
        except (OSError, AssertionError):
            pass
    mode(original)
    pathlib.Path(args.output).write_text(json.dumps(evidence, indent=2))
