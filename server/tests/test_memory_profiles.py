"""Two real managers and CPU fixtures: profile changes, drain, and startup gate."""
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import time
from http.client import HTTPConnection

ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=pathlib.Path(os.environ.get('LIGHT_TEST_OUTPUT', ROOT.parent/'build/memory-profile-tests'))
MANAGER=pathlib.Path(os.environ.get('LIGHT_TEST_MANAGER', ROOT.parent/'build/server/bin/light_manager.exe'))
OUT.mkdir(parents=True,exist_ok=True)
POLICY=OUT/'memory.json'
POLICY.write_text(json.dumps({'profile':'shared','max_context_tokens':81920,'min_context_tokens':2048,
    'headroom_mib':2048,'d1_reserve_mib':8192,'revision':1}))

def call(port,path,body=None,source=None):
    conn=HTTPConnection('127.0.0.1',port,timeout=20,source_address=source)
    conn.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),{'Content-Type':'application/json'})
    reply=conn.getresponse();status=reply.status;raw=reply.read();conn.close()
    try: result=json.loads(raw)
    except ValueError: result=raw.decode()
    return status,result

def wait(predicate,label,timeout=25):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        try:
            if predicate(): print(label,flush=True);return
        except (OSError,ValueError): pass
        time.sleep(.1)
    raise AssertionError(label)

processes=[]
logs=[]
try:
    for kind,port,backend,peer in [('light',8183,8184,8193),('d1',8193,8194,8183)]:
        base=OUT/kind;base.mkdir(exist_ok=True)
        config={'service_kind':kind,'host':'127.0.0.1','port':port,'upstream_port':backend,
            'engine':sys.executable,'engine_arguments':[str(ROOT/'tests/manager_fake_engine.py'),'--port',str(backend),'--delay','1'],
            'test_mode':True,'idle_ms':120000,'stop_grace_ms':5000,
            'memory_policy_file':str(POLICY),'memory_peer_port':peer}
        (base/'manager.json').write_text(json.dumps(config))
        state=base/'manager-state.json'
        if state.exists(): state.unlink()
        log=(base/'stdout.log').open('w');logs.append(log)
        processes.append(subprocess.Popen([str(MANAGER),'--config',str(base/'manager.json')],
            stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW))
    wait(lambda: call(8183,'/manager/memory')[0]==200 and call(8193,'/manager/memory')[0]==200,'Both controls available unloaded')
    assert call(8183,'/manager/memory',{'profile':'wrong'})[0]==400
    assert call(8183,'/manager/memory',{'headroom_mib':0})[0]==400
    assert call(8183,'/manager/memory',{'max_context_tokens':200705})[0]==400
    assert call(8183,'/manager/memory',{'d1_reserve_mib':0})[0]==400
    assert call(8183,'/manager/memory',{},('127.0.0.2',0))[0]==403
    print('Validation and local-only access pass',flush=True)
    decision={'state':'sample','questions':{'ok':{'type':'noul','instructions':'Is this a sample?'}}}
    assert call(8183,'/v1/generate',{})[0]==503
    wait(lambda: call(8183,'/manager/status')[1]['engine_ready'],'Light loads alone without warming d1')
    assert not call(8193,'/manager/status')[1]['engine_ready']
    args=call(8183,'/health')[1]['startup_arguments']
    assert args[args.index('--kv-max-tokens')+1]=='81920'
    assert args[args.index('--kv-reserve-mib')+1]=='512'
    assert call(8193,'/v1/decide',decision)[0]==503
    wait(lambda: all(call(p,'/manager/status')[1]['engine_ready'] for p in (8183,8193)),'Shared profile loads both engines')
    health=call(8183,'/health')[1]
    assert '--kv-headroom-mib' in health['startup_arguments']
    assert health['startup_arguments'][health['startup_arguments'].index('--kv-headroom-mib')+1]=='2048'
    assert health['startup_arguments'][health['startup_arguments'].index('--kv-max-tokens')+1]=='8192'
    assert call(8193,'/manager/pause',{})[0]==200
    wait(lambda: not call(8193,'/manager/memory')[1]['engine_running'] and
        call(8183,'/manager/status')[1]['engine_ready'] and
        not call(8183,'/manager/memory')[1]['shared_allocation'],'d1 unload restores the solo pool')
    args=call(8183,'/health')[1]['startup_arguments']
    assert args[args.index('--kv-max-tokens')+1]=='81920'
    assert call(8193,'/manager/resume',{})[0]==200
    wait(lambda: call(8193,'/manager/status')[1]['state']=='unloaded','d1 resumes unloaded')
    assert call(8193,'/v1/decide',decision)[0]==503
    wait(lambda: all(call(p,'/manager/status')[1]['reason']=='engine_ready' for p in (8183,8193))
         and call(8183,'/manager/memory')[1]['shared_allocation'],
         'Decision demand restores shared allocation')
    with concurrent.futures.ThreadPoolExecutor() as pool:
        work=pool.submit(call,8183,'/v1/generate',{'delay':4})
        wait(lambda: call(8183,'/manager/status')[1]['active_requests']>0,'Request is active')
        assert call(8183,'/manager/memory',{'profile':'completions','max_context_tokens':200704})[0]==202
        wait(lambda: call(8183,'/v1/generate',{})[0]==503,'New admission closes during transition')
        assert work.result()[0]==200
    wait(lambda: call(8183,'/manager/status')[1]['engine_ready'] and call(8183,'/manager/status')[1]['generation']>1 and not call(8183,'/manager/memory')[1]['pending'] and call(8193,'/manager/status')[1]['engine_pid']==0,'Completions profile drains and unloads d1')
    assert call(8193,'/v1/decide',decision)[1]['error']['code']=='memory_profile_disabled'
    args=call(8183,'/health')[1]['startup_arguments']
    assert args[args.index('--kv-headroom-mib')+1]=='2048'
    assert args[args.index('--kv-max-tokens')+1]=='200704'
    assert call(8183,'/manager/memory',{'profile':'shared','max_context_tokens':65536})[0]==202
    wait(lambda: call(8183,'/manager/memory')[1]['applied']['profile']=='shared' and not call(8193,'/manager/status')[1]['memory_profile_disabled'],'Shared policy restored')
    assert call(8193,'/v1/decide',decision)[0]==503
    wait(lambda: all(call(p,'/manager/status')[1]['engine_ready'] for p in (8183,8193)),'Both engines ready again')
    generation=call(8183,'/manager/status')[1]['generation']
    assert call(8183,'/v1/generate',{'async':True,'delay':4})[0]==202
    assert call(8183,'/manager/memory',{'headroom_mib':2304})[0]==202
    time.sleep(2)
    assert call(8183,'/manager/status')[1]['generation']==generation
    wait(lambda: call(8183,'/manager/status')[1]['generation']>generation and
        call(8183,'/manager/status')[1]['engine_ready'],'Asynchronous work drains before configuration reload')
    # Corrupt policy: fail closed, drain, recover after repair.
    saved=POLICY.read_text();POLICY.write_text('{broken')
    wait(lambda: call(8183,'/manager/status')[1]['memory_policy_pending'],'Unreadable policy closes admission')
    assert call(8183,'/v1/generate',{})[0]==503
    POLICY.write_text(saved)
    wait(lambda: not call(8183,'/manager/status')[1]['memory_policy_pending'],'Valid policy recovers')

    def reserved(port):
        _, status=call(port,'/manager/status')
        return (status['memory_policy']['profile']=='object3d' and not status['memory_policy_pending']
                and status['engine_pid']==0 and status['backend_active_requests']==0)

    assert call(8183,'/manager/memory',{'profile':'object3d'})[0]==202
    wait(lambda: all(reserved(p) for p in (8183,8193)), 'Both text engines release the Object3D GPU')
    assert call(8183,'/v1/generate',{})[1]['error']['code']=='object3d_gpu_reserved'
    assert call(8193,'/v1/decide',decision)[1]['error']['code']=='object3d_gpu_reserved'

    sys.path.insert(0, str(ROOT.parent/'object3d'))
    from native_gpu_lease import WindowsGpuLease
    mapped_ports={8081:8183, 8091:8193}
    lease=WindowsGpuLease(lambda port,path: call(mapped_ports[port],path)[1])
    try:
        code,body=call(8183,'/manager/memory',{'profile':'shared'})
        assert code==409 and body['error']['code']=='object3d_gpu_busy'
    finally:
        lease.release()
    assert call(8183,'/manager/memory',{'profile':'shared'})[0]==202
    print('PASS: memory profile integration',flush=True)
finally:
    for port in (8183,8193):
        try: call(port,'/shutdown',{})
        except OSError: pass
    for process in processes:
        try: process.wait(timeout=15)
        except subprocess.TimeoutExpired: process.kill();process.wait()
    for log in logs: log.close()
