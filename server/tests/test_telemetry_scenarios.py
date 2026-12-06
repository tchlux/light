import json, pathlib, tempfile, unittest
from tools.generate_schema_example import EVENTS
from tools.analyze_telemetry import read_events

class TelemetryScenarios(unittest.TestCase):
    def event(self,sequence,event,request_id=None,data=None):
        row={"schema_version":"1.0.0","session_id":"test","monotonic_ns":sequence,"utc":"2026-01-01T00:00:00Z","pid":1,"sequence":sequence,"event":event,"config_fingerprint":"f","data":data or {}}
        if request_id is not None: row["request_id"]=request_id
        return row
    def test_every_event_type_schema_valid(self):
        with tempfile.TemporaryDirectory() as td:
            path=pathlib.Path(td)/"events.jsonl"
            path.write_text("".join(json.dumps(self.event(i,e))+"\n" for i,e in enumerate(EVENTS,1)))
            events,errors=read_events([str(path)])
            self.assertEqual(errors,[]); self.assertEqual({e["event"] for e in events},set(EVENTS))
    def test_concurrent_streaming_and_cancellation_stages(self):
        rows=[]; sequence=0
        def add(event,rid,data=None):
            nonlocal sequence; sequence+=1; rows.append(self.event(sequence,event,rid,data))
        for rid,stage in enumerate(("waiting","prefilling","decoding","streaming"),1):
            add("submitted_to_scheduler",rid,{"token_ids":list(range(2048 if rid==1 else 8)),"prompt_tokens":2048 if rid==1 else 8})
            if stage!="waiting": add("admission_accepted",rid)
            if stage in ("prefilling","decoding","streaming"): add("prefill_chunk_started",rid)
            if stage in ("decoding","streaming"): add("prefill_chunk_completed",rid,{"duration_ns":1}); add("decode_ready",rid)
            if stage=="streaming": add("http_stream_chunk_emitted",rid,{"bytes":10})
            add("cancellation_requested",rid,{"stage":stage}); add("cancellation_observed",rid,{"stage":stage}); add("terminal_state_reached",rid,{"state":"cancelled","cancellation_cause":"test","generated_token_ids":[]}); add("resources_released",rid)
        self.assertEqual(len([r for r in rows if r["event"]=="cancellation_observed"]),4)
        self.assertEqual({r["data"].get("stage") for r in rows if r["event"]=="cancellation_requested"},{"waiting","prefilling","decoding","streaming"})
        self.assertGreater(len(rows[0]["data"]["token_ids"]),1000)
    def test_image_and_large_response_evidence_is_complete(self):
        original={"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}
        submitted=self.event(1,"submitted_to_scheduler",7,{"original_request":original,"rendered_prompt":"<|vision_start|><|image_pad|><|vision_end|>","token_ids":list(range(4096)),"prompt_tokens":4096,"image_count":1,"visual_position_count":1024,"image_control_boundaries":[0,1,2]})
        terminal=self.event(2,"terminal_state_reached",7,{"state":"completed","generated_token_ids":list(range(2048)),"response_text":"x"*65536,"usage":{"prompt_tokens":4096,"completion_tokens":2048}})
        self.assertEqual(len(submitted["data"]["token_ids"]),4096)
        self.assertEqual(submitted["data"]["original_request"],original)
        self.assertEqual(len(terminal["data"]["generated_token_ids"]),2048)
        self.assertEqual(len(terminal["data"]["response_text"]),65536)
if __name__=="__main__": unittest.main()
