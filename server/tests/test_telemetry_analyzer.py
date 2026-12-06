import argparse, json, pathlib, tempfile, unittest
from tools.analyze_telemetry import analyze, prefix_simulation, read_events

class AnalyzerTest(unittest.TestCase):
    def test_known_trace(self):
        with tempfile.TemporaryDirectory() as td:
            path=pathlib.Path(td)/"trace.jsonl"; seq=0; rows=[]
            def emit(kind,t,rid=None,**data):
                nonlocal seq; seq+=1; e={"schema_version":"1.0.0","session_id":"s","monotonic_ns":t,"utc":"2026-01-01T00:00:00Z","pid":1,"sequence":seq,"event":kind,"config_fingerprint":"f","data":data}
                if rid is not None:e["request_id"]=rid
                rows.append(json.dumps(e))
            tokens=list(range(512))
            emit("session_started",0)
            emit("submitted_to_scheduler",10,1,token_ids=tokens,prompt_tokens=512,rounded_reservation_tokens=1024,requested_context_tokens=520,output_limit=8,request_kind="chat")
            emit("admission_accepted",20,1); emit("prefill_chunk_completed",40,1,duration_ns=20,tokens=512); emit("first_token_emitted",50,1)
            emit("occupancy_sample",51,logical_active_width=1,physical_executor_width=4,kv_total_tokens=2048,kv_free_tokens=1024,kv_largest_free_tokens=1024,fragmentation_tokens=0)
            emit("decode_ready_stall",52,1,reason="prefill",duration_ns=7)
            emit("decode_step_completed",60,logical_width=1,physical_width=4,useful_tokens=1,physical_tokens=4,duration_ns=10)
            emit("occupancy_sample",65,logical_active_width=0,physical_executor_width=0,kv_total_tokens=2048,kv_free_tokens=2048,kv_largest_free_tokens=2048,fragmentation_tokens=0)
            emit("terminal_state_reached",70,1,state="completed",finish_reason="stop",generated_token_ids=[9,10],usage={"prompt_tokens":512,"completion_tokens":2},ttft_ns=40,latency_ns=60); emit("resources_released",71,1)
            emit("submitted_to_scheduler",80,2,token_ids=tokens,prompt_tokens=512,rounded_reservation_tokens=1024,requested_context_tokens=520,output_limit=8,request_kind="chat")
            emit("admission_deferred",81,blocker="lane_cap",duration_ns=3); emit("admission_accepted",90,2); emit("prefill_chunk_completed",110,2,duration_ns=20,tokens=512); emit("first_token_emitted",120,2)
            emit("terminal_state_reached",140,2,state="completed",finish_reason="length",generated_token_ids=[11],usage={"prompt_tokens":512,"completion_tokens":1},ttft_ns=40,latency_ns=60); emit("resources_released",141,2)
            path.write_text("\n".join(rows)+"\n")
            events,errors=read_events([str(path)]); args=argparse.Namespace(page_size=512,cache_bytes=1024*1024,kv_bytes=1,recurrent_bytes=0,max_entries=10,pin_active=False,persist_idle=True,no_exact=False)
            report=analyze(events,errors,args); m=report["measured"]; p=report["prefix_cache_estimates"][0]
            self.assertEqual(report["completeness"]["error_count"],0); self.assertEqual(m["admission_blocker_counts"],{"lane_cap":1}); self.assertEqual(m["useful_tokens"],1); self.assertEqual(m["physical_tokens"],4); self.assertEqual(m["decode_ready_stall_ns"],{"prefill":7}); self.assertEqual(m["time_weighted_logical_width_ns"],{"1":14}); self.assertEqual(p["exact_matched_tokens"],512); self.assertEqual(p["token_hit_rate"],.5)
            self.assertEqual(json.dumps(report,sort_keys=True),json.dumps(analyze(events,errors,args),sort_keys=True))
    def test_truncated_record_reported(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/"x.jsonl"; p.write_text('{"bad":')
            _,errors=read_events([str(p)]); self.assertEqual(len(errors),1)
    def test_prefix_partial_nonshared_and_eviction(self):
        common=list(range(512)); a=common+list(range(512,1024)); b=common+list(range(2000,2512)); c=list(range(3000,4024))
        requests=[{"id":1,"tokens":a,"arrival":1,"release":2,"prefill_ns":100,"class":"chat"},
                  {"id":2,"tokens":b,"arrival":3,"release":4,"prefill_ns":100,"class":"chat"},
                  {"id":3,"tokens":c,"arrival":5,"release":6,"prefill_ns":100,"class":"chat"}]
        result=prefix_simulation(requests,page_size=512,capacity=512,policy="lru",pinned=False,kv_bytes=1,recurrent_bytes=0,max_entries=1,persist_idle=True,exact=True)
        self.assertEqual(result["exact_matched_tokens"],0) # cumulative second-page state evicts the first prefix
        self.assertGreater(result["evictions"],0)
        result=prefix_simulation(requests[:2],page_size=512,capacity=4096,policy="lfu",pinned=True,kv_bytes=1,recurrent_bytes=0,max_entries=10,persist_idle=True,exact=True)
        self.assertEqual(result["exact_matched_tokens"],512)
        self.assertEqual(result["trace"][1]["pages"][0]["result"],"hit")
        self.assertEqual(result["trace"][1]["pages"][1]["result"],"miss")
    def test_monotonic_regression_detected(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/"x.jsonl"
            base={"schema_version":"1.0.0","session_id":"s","utc":"2026-01-01T00:00:00Z","pid":1,"event":"x","config_fingerprint":"f","data":{}}
            p.write_text(json.dumps(dict(base,sequence=1,monotonic_ns=20))+"\n"+json.dumps(dict(base,sequence=2,monotonic_ns=10))+"\n")
            _,errors=read_events([str(p)]); self.assertTrue(any("regressed" in x for x in errors))
if __name__=="__main__": unittest.main()
