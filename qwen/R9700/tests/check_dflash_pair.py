"""Lifecycle checks against a ready isolated backend with concurrent DFlash."""
import argparse,concurrent.futures,json,pathlib,time,urllib.request
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8188);p.add_argument('--output',required=True)
p.add_argument('--pressure',action='store_true');a=p.parse_args()
url=f'http://127.0.0.1:{a.port}';checks=[];ids=[]
def http(path,body=None,method=None):
    payload=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(url+path,payload,{'Content-Type':'application/json'},method=method)
    with urllib.request.urlopen(req,timeout=180) as f:return json.load(f)
def until(read,predicate,timeout=180):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        v=read()
        if predicate(v):return v
        time.sleep(.02)
    raise AssertionError(('timeout',v))
def check(name,value):
    assert value,name
    checks.append(name);print(name,flush=True)
def submit(n,seed=1,budget=2048):
    r=http('/v1/generate',{'prompt':'The integers from 1 to 1000, one per line:\n1\n2\n3\n',
      'max_generated_tokens':n,'total_context_tokens':max(budget,n+128),'ignore_eos':True,'wait':False,'seed':seed})
    ids.append(r['request_id']);return ids[-1]
def job(i):return http(f'/v1/requests/{i}')
def finish(i,n):
    r=until(lambda:job(i),lambda x:x['status']=='completed')
    check(f'length {i}: {n}',len(r['generated_tokens'])==n);return r['generated_tokens']
def status():return http('/control/dflash')
def mode(value):return http('/control/dflash',{'mode':value})
try:
    check('two speculative requests supported',status()['request_concurrency']==2)
    mode('on');until(status,lambda s:s['enabled'])
    reference=finish(submit(96),96)
    for lengths in [(2,96),(17,96),(96,33)]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            current=list(pool.map(submit,lengths))
        for i,n in zip(current,lengths):
            out=finish(i,n);check(f'paired greedy prefix {n}',out==reference[:n])
    # Cancel either cache slot while its peer continues, then reuse the slot.
    for cancel_index in (0,1):
        current=[submit(256),submit(256)]
        until(lambda:http('/metrics'),lambda m:m['admitted']==2)
        http(f'/v1/requests/{current[cancel_index]}',method='DELETE')
        until(lambda:job(current[cancel_index]),lambda r:r['status']=='cancelled')
        check(f'cancel lane {cancel_index}',True)
        reused=submit(64)
        finish(current[1-cancel_index],256)
        check('cache reused after cancellation',finish(reused,64)==reference[:64])
    # Mode changes must never retain stale draft state.
    active=[submit(128),submit(128)]
    until(lambda:http('/metrics'),lambda m:m['admitted']==2)
    mode('off');until(status,lambda s:not s['enabled'])
    for i in active:finish(i,128)
    mode('on');until(status,lambda s:s['enabled'])
    check('cache reset after mode change',finish(submit(96),96)==reference)
    if a.pressure:
        before=http('/metrics')['context_pauses']
        current=[submit(8192,budget=49152),submit(8192,budget=49152)]
        results=[finish(i,8192) for i in current]
        m=http('/metrics')
        check('KV pressure exercised pause and resume',m['context_pauses']>before and m['context_resumes']>0)
        check('pause and resume preserves both greedy streams',results[0]==results[1])
    m=http('/metrics')
    check('no inference errors',m['consecutive_inference_failures']==0 and m['sampling_failures']==0 and m['prefill_failures']==0)
    check('two lane steps executed',m['cohorts']['2']['steps']>0)
finally:
    for i in ids:
        try:
            if job(i)['status'] not in ('completed','cancelled','failed'):http(f'/v1/requests/{i}',method='DELETE')
        except OSError:pass
    pathlib.Path(a.output).write_text(json.dumps({'passed':checks,'request_ids':ids},indent=2))
