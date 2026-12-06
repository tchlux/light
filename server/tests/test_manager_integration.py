"""Runs only the native manager and CPU fixtures, on isolated loopback ports."""
import argparse, concurrent.futures, ctypes, hashlib, http.client, json, pathlib
import os, subprocess, sys, time, urllib.error, urllib.request
from http.client import HTTPConnection

parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
parser.add_argument('--manager', required=True, type=pathlib.Path);args=parser.parse_args();root=pathlib.Path(__file__).resolve().parents[1]
out=pathlib.Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
manager=None;game=None;results=[]
binary = args.manager.resolve()
fake_game = binary.with_name("manager_fake_game.exe")
def http(path, body=None, method=None):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request('http://127.0.0.1:8083'+path,data=data,method=method,headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=12) as r:return r.status,r.read()
    except urllib.error.HTTPError as e:return e.code,e.read()
def status():return json.loads(http('/manager/status')[1])
def wait_state(expected,timeout=15):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        try:
            s=status()
            if s.get('state') == expected and 'engine_pid' in s:
                return s
        except OSError:pass
        time.sleep(.1)
    raise AssertionError(f'Expected {expected}: {status()}')
def check(name,condition):
    assert condition,name
    results.append(name);print(name,flush=True)
def cold_load():
    check('cold request returns 503',http('/v1/chat/completions',{'test':1})[0]==503)
    return wait_state('ready')
try:
    cfg={'host':'127.0.0.1','port':8083,'upstream_port':8084,'engine':str(pathlib.Path(sys.executable)),
         'engine_arguments':[str(root/'tests/manager_fake_engine.py'),'--port','8084','--delay','.2','--ignore-shutdown'],
         'game_executables':[str(fake_game)], 'test_mode':True,
         'idle_ms':2200,'startup_ms':10000,'stop_grace_ms':800,'game_exit_delay_ms':700}
    (out/'manager.json').write_text(json.dumps(cfg))
    # Uptime stamps crossed from 9 to 10 digits. Filename order must not
    # delete the newer log in favor of an older, lexically larger stamp.
    archive=out/'logs';archive.mkdir()
    for i in range(30):
        path=archive/f'managed-engine-{999999900+i}.log'
        path.write_text('old');os.utime(path,(1,1))
    recent=archive/'managed-engine-1000000000.log'
    recent.write_text('recent')
    log=open(out/'stdout.log','w')
    manager=subprocess.Popen([str(binary),'--config',str(out/'manager.json')],stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    s=wait_state('unloaded');check('starts unloaded',s['engine_pid']==0)
    check('unloaded dflash control does not wake engine',http('/manager/dflash',{'mode':'on'})[0]==503 and status()['state']=='unloaded' and status()['generation']==0)
    check('memory under 100 MB',s['private_bytes']<100_000_000 and s['working_set_bytes']<100_000_000)
    code,payload=http('/docs');check('docs available while unloaded',code==200 and b'NEVER' in payload)
    code,payload=http('/health');r=json.loads(payload)
    check('unloaded health explains demand without waking',code==503 and r['error']['code']=='engine_unloaded' and 'NEVER' in r['guidance']['next_action'] and status()['state']=='unloaded')
    code,payload=http('/v1/models');r=json.loads(payload)
    check('model discovery explains explicit configuration',code==404 and 'Qwen3.8-27B' in r['guidance']['next_action'] and not r['guidance']['retryable'])
    code,payload=http('/unknown');r=json.loads(payload)
    check('unknown routes have recovery guidance',code==404 and r['guidance']['documentation_url']=='/docs')
    conn=HTTPConnection('127.0.0.1',8083);conn.request('GET','/docs');reply=conn.getresponse()
    check('responses link to usage',reply.status==200 and '</docs>' in reply.getheader('Link',''));reply.read();conn.close()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rs=list(pool.map(lambda _:http('/v1/chat/completions',{'cold':1})[0],range(8)))
    check('concurrent cold requests all retryable',all(x==503 for x in rs))
    s=wait_state('ready');check('one engine generation',s['generation']==1)
    check('console retention keeps newest log across timestamp widths',recent.exists())
    code,payload=http('/manager/dflash');check('dflash control GET forwarded',code==200 and json.loads(payload)['mode']=='auto')
    code,payload=http('/manager/dflash',{'mode':'off'});check('dflash control POST forwarded',code==202 and json.loads(payload)['mode']=='off')
    code,payload=http('/manager/dflash',{'mode':'invalid'});check('dflash invalid mode preserved',code==400)
    local=HTTPConnection('127.0.0.1',8083,source_address=('127.0.0.2',0));local.request('POST','/manager/dflash',json.dumps({'mode':'on'}),{'Content-Type':'application/json'});reply=local.getresponse()
    check('dflash control rejects non-operator address',reply.status==403);reply.read();local.close()
    code,payload=http('/v1/chat/completions',{'error_status':400});r=json.loads(payload)
    check('upstream error details preserved with corrective action',code==400 and r['error']['message']=='unsupported test field' and not r['guidance']['retryable'] and 'Correct' in r['guidance']['next_action'])
    body={'text':'x'*(2*1024*1024)};code,payload=http('/v1/chat/completions',body);r=json.loads(payload)
    check('large body forwarded without alteration',code==200 and r['sha256']==hashlib.sha256(json.dumps(body).encode()).hexdigest())
    code,payload=http('/v1/chat/completions',{'stream':True});check('stream proxy completes',code==200 and b'data: [DONE]' in payload)
    code,payload=http('/v1/chat/completions',{'stream':True,'stream_error':True})
    check('fragmented stream errors have guidance and no success marker',code==200 and b'next_action' in payload and b'test failure' in payload and b'[DONE]' not in payload)
    check('cancel route preserved',http('/v1/requests/'+str((s['generation']<<32)|1),method='DELETE')[0]==200)
    wait_state('unloaded');check('idle unload despite status polling',status()['engine_pid']==0)
    cold_load()
    # A real OS process match, not a mocked game signal.
    pending=concurrent.futures.ThreadPoolExecutor(max_workers=1)
    inflight=pending.submit(http,'/v1/chat/completions',{'delay':10})
    time.sleep(.2)
    game=subprocess.Popen([str(fake_game)],creationflags=subprocess.CREATE_NO_WINDOW)
    start=time.monotonic();wait_state('gaming_blocked');check('game unload within five seconds',time.monotonic()-start<5)
    check('active request cancelled by game',inflight.result(timeout=3)[0]==503);pending.shutdown()
    code,payload=http('/v1/chat/completions',{'test':1});r=json.loads(payload)
    check('requests cannot load during gaming',code==503)
    check('gaming errors direct clients to wait for game exit',not r['guidance']['retryable'] and 'games exit' in r['guidance']['next_action'])
    g=status()['generation'];time.sleep(.4);check('no restart while game lives',status()['generation']==g)
    game.terminate();game.wait();game=None
    wait_state('unloaded');check('game exit stays unloaded',status()['generation']==g)
    http('/manager/pause',{});wait_state('manually_paused');check('manual pause rejects demand',http('/v1/chat/completions',{})[0]==503)
    http('/manager/resume',{});wait_state('unloaded')
    cold_load()
    code,payload=http('/v1/generate',{'async':True,'delay':4});async_id=json.loads(payload)['request_id']
    check('async submission accepted with generation ID',code==202 and async_id>>32==status()['generation'])
    check('old cancellation cannot target new engine',http('/v1/requests/'+str((1<<32)|1),method='DELETE')[0]==404)
    time.sleep(2.7);check('async engine work prevents idle unload',status()['state']=='ready')
    # A disconnected nonstream client must not retain its proxy lease.
    conn=HTTPConnection('127.0.0.1',8083);conn.request('POST','/v1/chat/completions',json.dumps({'delay':8}),{'Content-Type':'application/json'});time.sleep(.2);conn.close()
    end=time.monotonic()+3
    while time.monotonic()<end and status()['active_requests']:time.sleep(.1)
    check('disconnected client releases request promptly',status()['active_requests']==0)
    # Active requests hold the engine beyond its idle deadline.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        request=pool.submit(http,'/v1/chat/completions',{'delay':3.2})
        time.sleep(2.7);check('active request prevents idle unload',status()['state']=='ready');check('long request completes',request.result()[0]==200)
    wait_state('unloaded')
    s=status();check('unloaded memory remains bounded',s['private_bytes']<100_000_000 and s['working_set_bytes']<100_000_000)
    http('/shutdown',{});manager.wait(timeout=10);check('intentional quit exits cleanly',manager.returncode==0)
    check('no retained upload files',not list((out/'logs').glob('lmr*.tmp')))
    # Persisted pause and generation survive a complete manager replacement.
    state=json.loads((out/'manager-state.json').read_text());state['paused']=True
    (out/'manager-state.json').write_text(json.dumps(state))
    manager=subprocess.Popen([str(binary),'--config',str(out/'manager.json')],stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    wait_state('manually_paused');check('pause survives manager restart',http('/v1/chat/completions',{})[0]==503)
    http('/manager/resume',{});wait_state('unloaded');cold_load()
    current=status();check('generation survives manager restart',current['generation']>s['generation'])
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32];kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x100000,False,current['engine_pid']);assert handle
    manager.kill();manager.wait(timeout=5)
    check('manager crash kills child job',kernel.WaitForSingleObject(handle,5000)==0);kernel.CloseHandle(handle)
    (out/'results.json').write_text(json.dumps({'passed':results,'memory':s},indent=2))
finally:
    if game and game.poll() is None:game.terminate();game.wait()
    if manager and manager.poll() is None:
        try:http('/shutdown',{});manager.wait(timeout=10)
        except Exception:manager.kill();manager.wait()
