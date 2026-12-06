#!/usr/bin/env python3
import json, pathlib

out=pathlib.Path("tests/artifacts/synthetic-session.jsonl"); out.parent.mkdir(parents=True,exist_ok=True)
rows=[]; seq=0
def emit(event,t,request_id=None,**data):
    global seq
    seq+=1; row={"schema_version":"1.0.0","session_id":"synthetic-known-answer","monotonic_ns":t,"utc":"2026-08-30T00:00:00.000Z","pid":4242,"sequence":seq,"event":event,"config_fingerprint":"synthetic|ctx=2048|lanes=8","data":data}
    if request_id is not None: row["request_id"]=request_id
    rows.append(row)
tokens=list(range(512))
emit("session_started",0,mode="diagnostic")
emit("submitted_to_scheduler",10,1,request_kind="chat",original_request={"messages":[{"role":"user","content":"A"}]},rendered_prompt="A",token_ids=tokens,prompt_tokens=512,text_positions=512,visual_positions=0,image_count=0,output_limit=8,requested_context_tokens=520,rounded_reservation_tokens=768,sampling={"seed":1})
emit("admission_attempted",11,admitted_count=0,lane_cap=8,queue_depth=1,kv_total_tokens=2048,kv_free_tokens=2048,kv_largest_free_tokens=2048)
emit("admission_accepted",20,1,kv_base_token=0,reserved_tokens=768,recurrent_slot=0)
emit("prefill_chunk_started",21,1,chunk_index=0,tokens=512); emit("prefill_chunk_completed",41,1,chunk_index=0,tokens=512,duration_ns=20)
emit("decode_ready",42,1); emit("first_token_emitted",50,1,token_id=9,decoded_text="x")
emit("decode_scheduling_decision",51,eligible_request_ids=[1],selected_request_ids=[1],logical_width=1,physical_width=4,padded_lanes=3)
emit("decode_step_started",52,request_ids=[1],logical_width=1,physical_width=4,useful_tokens=1,physical_tokens=4)
emit("decode_step_completed",62,request_ids=[1],logical_width=1,physical_width=4,useful_tokens=1,physical_tokens=4,duration_ns=10)
emit("stream_chunk_emitted",63,1,token_id=10,decoded_text_increment="y")
emit("terminal_state_reached",70,1,state="completed",finish_reason="stop",generated_token_ids=[9,10],response_text="xy",usage={"prompt_tokens":512,"completion_tokens":2},ttft_ns=40,latency_ns=60); emit("resources_released",71,1)
emit("submitted_to_scheduler",80,2,request_kind="chat",original_request={"messages":[{"role":"user","content":"A"}]},rendered_prompt="A",token_ids=tokens,prompt_tokens=512,text_positions=512,visual_positions=0,image_count=0,output_limit=8,requested_context_tokens=520,rounded_reservation_tokens=768,sampling={"seed":2})
emit("admission_attempted",81,admitted_count=8,lane_cap=8,queue_depth=1,kv_total_tokens=2048,kv_free_tokens=1280,kv_largest_free_tokens=1280)
emit("admission_deferred",82,blocker="lane_cap",duration_ns=3,reservation_tokens=768,fits_total_free=True,fits_largest_span=True)
emit("admission_accepted",90,2,kv_base_token=768,reserved_tokens=768,recurrent_slot=1)
emit("prefill_chunk_started",91,2,chunk_index=0,tokens=512); emit("prefill_chunk_completed",111,2,chunk_index=0,tokens=512,duration_ns=20)
emit("decode_ready",112,2); emit("first_token_emitted",120,2,token_id=11,decoded_text="z")
emit("terminal_state_reached",140,2,state="completed",finish_reason="length",generated_token_ids=[11],response_text="z",usage={"prompt_tokens":512,"completion_tokens":1},ttft_ns=40,latency_ns=60); emit("resources_released",141,2)
emit("session_stopping",150)
out.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows),encoding="utf-8")
print(out)
