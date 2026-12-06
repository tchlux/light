#!/usr/bin/env python3
"""Deterministic analyzer for Light telemetry schema 1.x JSONL sessions."""
from __future__ import annotations
import argparse, collections, hashlib, html, json, math, pathlib, statistics, sys
from dataclasses import dataclass
from typing import Any, Iterable

SCHEMA_MAJOR = 1

def percentile(values: list[float], q: float) -> float:
    if not values: return 0.0
    x = sorted(values); p = (len(x) - 1) * q; lo = int(p); hi = min(lo + 1, len(x) - 1)
    return x[lo] + (x[hi] - x[lo]) * (p - lo)

def dist(values: Iterable[float]) -> dict[str, float]:
    v = list(values)
    return {"count": len(v), "min": min(v, default=0), "p50": percentile(v, .5),
            "p95": percentile(v, .95), "p99": percentile(v, .99),
            "max": max(v, default=0), "mean": statistics.fmean(v) if v else 0}

def read_events(paths: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    events, errors = [], []
    for name in paths:
        with open(name, "rb") as f:
            for line_no, raw in enumerate(f, 1):
                try: event = json.loads(raw)
                except Exception as exc:
                    errors.append(f"{name}:{line_no}: invalid/truncated JSON: {exc}"); continue
                missing = [k for k in ("schema_version", "session_id", "monotonic_ns", "utc", "pid", "sequence", "event", "config_fingerprint", "data") if k not in event]
                if missing: errors.append(f"{name}:{line_no}: missing {','.join(missing)}"); continue
                if int(str(event["schema_version"]).split('.')[0]) != SCHEMA_MAJOR:
                    errors.append(f"{name}:{line_no}: unsupported schema {event['schema_version']}"); continue
                events.append(event)
    events.sort(key=lambda e: (e["session_id"], int(e["sequence"])))
    last: dict[str, tuple[int, int]] = {}
    for e in events:
        prior = last.get(e["session_id"])
        current = int(e["sequence"]), int(e["monotonic_ns"])
        if prior and current[0] <= prior[0]: errors.append(f"session {e['session_id']}: non-increasing sequence")
        if prior and current[1] < prior[1]: errors.append(f"session {e['session_id']}: monotonic timestamp regressed")
        last[e["session_id"]] = current
    return events, errors

def request_class(data: dict[str, Any]) -> str:
    if data.get("image_count", 0): return "vision"
    return str(data.get("request_kind", "unknown"))

@dataclass
class CacheEntry:
    key: str; tokens: int; cost: int; inserted: int; last: int; uses: int = 0; pinned_until: int = 0

def prefix_simulation(requests: list[dict[str, Any]], *, page_size: int, capacity: int,
                      policy: str, pinned: bool, kv_bytes: int, recurrent_bytes: int,
                      max_entries: int, persist_idle: bool, exact: bool) -> dict[str, Any]:
    cache: dict[str, CacheEntry] = {}; trace=[]; clock=0; evictions=0; occupancy=0; prior_release=None
    eligible=matched=prompt_total=request_hits=0; reuse_dist=[]; retention=[]; working=set(); by_band=collections.defaultdict(lambda: [0,0]); by_class=collections.defaultdict(lambda: [0,0])
    def evict(need: int, now: int) -> None:
        nonlocal evictions, occupancy
        while cache and (occupancy + need > capacity or len(cache) >= max_entries):
            candidates=[v for v in cache.values() if not pinned or v.pinned_until <= now]
            if not candidates: break
            victim=min(candidates, key=(lambda x: x.last) if policy == "lru" else (lambda x: (x.uses, x.last)))
            occupancy -= victim.cost; del cache[victim.key]; evictions += 1
    for r in sorted(requests, key=lambda x: (x["arrival"], x["id"])):
        clock += 1; ids=r["tokens"]; prompt_total += len(ids); got=0; req_trace=[]
        band = "<512" if len(ids)<512 else ("512-2047" if len(ids)<2048 else "2048+"); cls=r["class"]
        if not persist_idle and cache and prior_release is not None and r["arrival"] > prior_release: cache.clear(); occupancy=0
        for start in range(0, len(ids), page_size):
            page=ids[start:start+page_size]
            if len(page)<page_size: break
            eligible += len(page); key=hashlib.sha256(json.dumps(ids[:start+page_size],separators=(',',':')).encode()).hexdigest(); working.add(key)
            hit=key in cache and (not exact or cache[key].key == key)
            if hit:
                e=cache[key]; got += len(page); matched += len(page); reuse_dist.append(clock-e.last); retention.append(max(0,r["arrival"]-e.inserted)); e.last=clock; e.uses+=1
            else:
                cost=len(page)*kv_bytes + recurrent_bytes; evict(cost, r["arrival"])
                if cost <= capacity and len(cache)<max_entries:
                    cache[key]=CacheEntry(key,len(page),cost,r["arrival"],clock,0,r["release"] if pinned else 0); occupancy += cost
            req_trace.append({"page":start//page_size,"tokens":len(page),"hash":key,"result":"hit" if hit else "miss","reason":"exact_cache_match" if hit else "not_resident"})
        request_hits += bool(got); by_band[band][0]+=len(ids); by_band[band][1]+=got; by_class[cls][0]+=len(ids); by_class[cls][1]+=got
        trace.append({"request_id":r["id"],"matched_tokens":got,"pages":req_trace,"occupancy_bytes":occupancy})
        prior_release=max(prior_release or r["release"],r["release"])
    prefill_ns=sum(r["prefill_ns"] for r in requests); avoidable=sum(r["prefill_ns"]*(sum(1 for p in trace[i]["pages"] if p["result"]=="hit")*page_size/max(1,len(r["tokens"]))) for i,r in enumerate(requests))
    ratio=lambda a,b: a/b if b else 0
    return {"policy":policy,"assumptions":{"estimate":True,"page_size":page_size,"capacity_bytes":capacity,"active_pages_pinned":pinned,"kv_bytes_per_token":kv_bytes,"recurrent_bytes_per_page":recurrent_bytes,"exact_verification":exact,"persist_across_idle":persist_idle},
      "eligible_prompt_tokens":eligible,"exact_matched_tokens":matched,"recoverable_prompt_token_fraction":ratio(matched,prompt_total),"avoidable_prefill_fraction":ratio(matched,prompt_total),
      "request_hit_rate":ratio(request_hits,len(requests)),"token_hit_rate":ratio(matched,eligible),"evictions":evictions,"working_set_pages":len(working),"final_occupancy_bytes":occupancy,
      "reuse_distance":dist(reuse_dist),"retention_required_ns":dist(retention),"estimated_prefill_wall_ns_avoidable":avoidable,"measured_prefill_wall_ns":prefill_ns,
      "by_prompt_band":{k:{"prompt_tokens":v[0],"matched_tokens":v[1],"fraction":ratio(v[1],v[0])} for k,v in sorted(by_band.items())},
      "by_request_class":{k:{"prompt_tokens":v[0],"matched_tokens":v[1],"fraction":ratio(v[1],v[0])} for k,v in sorted(by_class.items())},"trace":trace}

def analyze(events: list[dict[str, Any]], errors: list[str], args: argparse.Namespace) -> dict[str, Any]:
    by_req=collections.defaultdict(list); kinds=collections.Counter(e["event"] for e in events)
    for e in events:
        if "request_id" in e: by_req[int(e["request_id"])].append(e)
    requests=[]; completeness=[]; request_decomposition={}
    required=("submitted_to_scheduler","admission_accepted","prefill_chunk_completed","first_token_emitted","terminal_state_reached","resources_released")
    for rid,evs in sorted(by_req.items()):
        submit=next((e for e in evs if e["event"]=="submitted_to_scheduler"),None)
        if not submit: continue
        terminal=next((e for e in reversed(evs) if e["event"]=="terminal_state_reached"),None)
        d=submit["data"]; td=terminal["data"] if terminal else {}; grouped=collections.defaultdict(list)
        for e in evs: grouped[e["event"]].append(e)
        times={k:int(v[0]["monotonic_ns"]) for k,v in grouped.items()}
        arrival=int(submit["monotonic_ns"]); end=int(terminal["monotonic_ns"]) if terminal else arrival
        prefill=sum(int(e["data"].get("duration_ns",0)) for e in grouped["prefill_chunk_completed"])
        sample_ns=sum(int(e["data"].get("duration_ns",0)) for e in grouped["sampling_detokenization_completed"])
        queue_ns=max(0,times.get("admission_accepted",arrival)-arrival)
        decode_wait=sum(int(e["data"].get("duration_ns",0)) for e in grouped["decode_ready_stall"])
        latency=int(td.get("latency_ns",end-arrival)); known=queue_ns+prefill+sample_ns
        req={"id":rid,"tokens":list(map(int,d.get("token_ids",[]))),"arrival":arrival,"release":times.get("resources_released",end),"end":end,"prefill_ns":prefill,"class":request_class(d),"finish":td.get("finish_reason",td.get("state","incomplete")),"completion":len(td.get("generated_token_ids",[])),"cap":int(d.get("output_limit",0)),"reserved":int(d.get("rounded_reservation_tokens",0)),"requested":int(d.get("requested_context_tokens",0)),"ttft":int(td.get("ttft_ns",0)),"latency":latency,"admission_delay":queue_ns,"decode_wait_ns":decode_wait,"cancelled":td.get("state")=="cancelled"}
        requests.append(req); request_decomposition[str(rid)]={"queue_admission_ns":queue_ns,"prefill_executor_ns":prefill,"decode_ready_stall_ns":decode_wait,"sampling_detokenization_ns":sample_ns,"other_residence_ns":max(0,latency-known)}
        present=set(grouped); terminal_state=td.get("state")
        lifecycle_required=("submitted_to_scheduler","terminal_state_reached","resources_released") if terminal_state=="cancelled" else required
        for name in lifecycle_required:
            if name not in present: completeness.append(f"request {rid}: missing {name}")
        generated=td.get("generated_token_ids",[]); usage=td.get("usage",{})
        if usage and usage.get("completion_tokens")!=len(generated): completeness.append(f"request {rid}: usage/generated mismatch")
        if d.get("prompt_tokens",len(req["tokens"]))!=len(req["tokens"]): completeness.append(f"request {rid}: prompt count/token mismatch")
        if req["reserved"] and req["requested"]>req["reserved"]: completeness.append(f"request {rid}: requested exceeds reservation")
    steps=[e for e in events if e["event"]=="decode_step_completed"]
    blockers=collections.Counter(); blocker_ns=collections.Counter(); stalls=collections.Counter(); stall_ns=collections.Counter()
    for e in events:
        d=e["data"]
        if e["event"]=="admission_deferred" and (d.get("blocker")!="scheduler_delay" or int(d.get("reservation_tokens",0))>0): blockers[d.get("blocker","other")]+=1; blocker_ns[d.get("blocker","other")]+=int(d.get("duration_ns",0))
        if e["event"]=="admission_blocker_duration": blocker_ns[d.get("blocker","other")]+=int(d.get("duration_ns",0))
        if e["event"]=="decode_ready_stall": stalls[d.get("reason","other")]+=1; stall_ns[d.get("reason","other")]+=int(d.get("duration_ns",0))
    sessions=collections.defaultdict(list)
    for e in events: sessions[e["session_id"]].append(int(e["monotonic_ns"]))
    process_wall=sum(max(v)-min(v) for v in sessions.values() if v)
    durations=collections.Counter()
    phase_map={"model_loading_completed":"startup_model_loading_ns","template_construction_completed":"template_construction_ns","tokenization_completed":"tokenization_ns","image_decoding_completed":"image_work_ns","image_preprocessing_completed":"image_work_ns","image_encoding_completed":"image_work_ns","compaction_completed":"kv_allocation_compaction_ns","prefill_chunk_completed":"prefill_execution_ns","decode_step_completed":"decode_execution_ns","sampling_detokenization_completed":"sampling_detokenization_ns","http_response_closed":"streaming_http_ns"}
    for e in events:
        if e["event"] in phase_map: durations[phase_map[e["event"]]]+=int(e["data"].get("duration_ns",0))
    executor_ns=durations["prefill_execution_ns"]+durations["decode_execution_ns"]
    # Worker executor phases are non-overlapping. HTTP/template/tokenization can overlap and are reported separately.
    nonoverlap=durations["startup_model_loading_ns"]+executor_ns+durations["kv_allocation_compaction_ns"]
    timeline=dict(durations); timeline["idle_and_unattributed_ns"]=max(0,process_wall-nonoverlap); timeline["unattributed_fraction"]=timeline["idle_and_unattributed_ns"]/process_wall if process_wall else 0; timeline["overlap_note"]="HTTP, template, tokenization, image, and sampling durations can overlap request residence or worker execution."
    for category in ("request_parsing_validation_ns","queue_waiting_process_ns","synchronization_lock_waiting_ns","cleanup_ns"):
        timeline.setdefault(category,0)
    timeline["measurement_scope"]={"non_overlapping":["startup_model_loading_ns","kv_allocation_compaction_ns","prefill_execution_ns","decode_execution_ns","idle_ns","unattributed_ns"],"overlapping":["template_construction_ns","tokenization_ns","image_work_ns","sampling_detokenization_ns","streaming_http_ns"],"aggregate_request_only":["queue_waiting_process_ns"]}
    useful=sum(int(e["data"].get("useful_tokens",0)) for e in steps); physical=sum(int(e["data"].get("physical_tokens",0)) for e in steps); decode_ns=durations["decode_execution_ns"]
    logical=collections.Counter(str(e["data"].get("logical_width",0)) for e in steps); physical_d=collections.Counter(str(e["data"].get("physical_width",0)) for e in steps)
    cohort=collections.defaultdict(lambda:{"steps":0,"useful":0,"physical":0,"executor_ns":0})
    for e in steps:
        k=f"B{e['data'].get('logical_width',0)}->B{e['data'].get('physical_width',0)}"; x=cohort[k]; x["steps"]+=1; x["useful"]+=int(e["data"].get("useful_tokens",0)); x["physical"]+=int(e["data"].get("physical_tokens",0)); x["executor_ns"]+=int(e["data"].get("duration_ns",0))
    occupancy=[e for e in events if e["event"]=="occupancy_sample"]; logical_weight=collections.Counter(); physical_weight=collections.Counter(); kv_samples=[]
    for a,b in zip(occupancy,occupancy[1:]):
        dt=max(0,int(b["monotonic_ns"])-int(a["monotonic_ns"])); logical_weight[str(a["data"].get("logical_active_width",0))]+=dt; physical_weight[str(a["data"].get("physical_executor_width",0))]+=dt; kv_samples.append({"monotonic_ns":a["monotonic_ns"],"total":a["data"].get("kv_total_tokens",0),"free":a["data"].get("kv_free_tokens",0),"largest":a["data"].get("kv_largest_free_tokens",0),"fragmentation":a["data"].get("fragmentation_tokens",0)})
    sampled_idle=max(0,logical_weight.get("0",0)-executor_ns)
    timeline["idle_ns"]=min(max(0,process_wall-nonoverlap),sampled_idle)
    timeline["unattributed_ns"]=max(0,process_wall-nonoverlap-timeline["idle_ns"])
    timeline["unattributed_fraction"]=timeline["unattributed_ns"]/process_wall if process_wall else 0
    timeline.pop("idle_and_unattributed_ns",None)
    policies=[prefix_simulation(requests,page_size=args.page_size,capacity=args.cache_bytes,policy=p,pinned=args.pin_active,kv_bytes=args.kv_bytes,recurrent_bytes=args.recurrent_bytes,max_entries=args.max_entries,persist_idle=args.persist_idle,exact=not args.no_exact) for p in ("lru","lfu")]
    capacity_alternatives=[]
    for capacity in (getattr(args,"cache_alternatives",None) or [args.cache_bytes]): capacity_alternatives.append(prefix_simulation(requests,page_size=args.page_size,capacity=capacity,policy="lru",pinned=args.pin_active,kv_bytes=args.kv_bytes,recurrent_bytes=args.recurrent_bytes,max_entries=args.max_entries,persist_idle=args.persist_idle,exact=not args.no_exact))
    granularity=256
    tranches={}
    for tranche in getattr(args,"reservation_tranches",[256,512,1024]): tranches[str(tranche)]={"reserved_tokens":sum(math.ceil((len(r["tokens"])+min(r["cap"],tranche))/granularity)*granularity for r in requests),"estimated_saved_tokens":sum(r["reserved"]-math.ceil((len(r["tokens"])+min(r["cap"],tranche))/granularity)*granularity for r in requests)}
    peak_recorded=0
    points=[]
    for r in requests: points.extend([(r["arrival"],1),(r["release"],-1)])
    active=0
    for _,delta in sorted(points,key=lambda x:(x[0],x[1])): active+=delta; peak_recorded=max(peak_recorded,active)
    counterfactuals={"label":"ESTIMATES, NOT MEASURED","assumptions":["Recorded arrivals, request lifetimes, and measured executor costs remain representative.","Reservation alternatives do not model changed completion lengths.","Ideal-width ceilings ignore kernel and memory scaling nonlinearities."],"reservation_tranches":tranches,"kv_capacity_alternatives":[{"tokens":c,"requests_larger_than_capacity":sum(r["reserved"]>c for r in requests)} for c in getattr(args,"kv_capacities",[262144])],"lane_cap_alternatives":[{"lanes":c,"recorded_peak":peak_recorded,"peak_excess":max(0,peak_recorded-c)} for c in getattr(args,"lane_caps",[1,4,8])],"batching_delay_alternatives_ns":[{"delay_ns":d,"maximum_added_wait_ns":d} for d in getattr(args,"batch_delays",[0,1000000,2000000])],"prefix_capacity_alternatives":capacity_alternatives,"perfect_b2_b3_saved_physical_tokens":sum(max(0,int(e["data"].get("physical_tokens",0))-int(e["data"].get("useful_tokens",0))) for e in steps if int(e["data"].get("logical_width",0)) in (2,3)),"ideal_sustained_b4_tokens_per_s":4e9*len(steps)/decode_ns if decode_ns else 0,"ideal_sustained_b8_tokens_per_s":8e9*len(steps)/decode_ns if decode_ns else 0}
    wall_s=process_wall/1e9; prompt=sum(len(r["tokens"]) for r in requests); generated=sum(r["completion"] for r in requests)
    cpu_by_session=collections.defaultdict(list)
    for e in events:
        if "process_cpu_ns" in e: cpu_by_session[e["session_id"]].append(int(e["process_cpu_ns"]))
    cpu_time=sum(max(v)-min(v) for v in cpu_by_session.values() if v)
    measured={"sessions":len(sessions),"events":len(events),"event_counts":dict(sorted(kinds.items())),"requests":len(requests),"process_wall_ns":process_wall,"process_wall_decomposition":timeline,"request_latency_decomposition":request_decomposition,"aggregate_request_residence_ns":sum(r["latency"] for r in requests),"throughput_requests_per_s":len(requests)/wall_s if wall_s else 0,"prompt_tokens_per_s":prompt/wall_s if wall_s else 0,"generated_tokens_per_s":generated/wall_s if wall_s else 0,"ttft_ns":dist(r["ttft"] for r in requests),"latency_ns":dist(r["latency"] for r in requests),"queue_admission_delay_ns":dist(r["admission_delay"] for r in requests),"time_weighted_logical_width_ns":dict(sorted(logical_weight.items())),"time_weighted_physical_width_ns":dict(sorted(physical_weight.items())),"step_weighted_logical_width":dict(sorted(logical.items())),"step_weighted_physical_width":dict(sorted(physical_d.items())),"cohorts":dict(sorted(cohort.items())),"useful_tokens":useful,"physical_tokens":physical,"padding_fraction":(physical-useful)/physical if physical else 0,"lane_seconds":sum(int(e["data"].get("logical_width",0))*int(e["data"].get("duration_ns",0)) for e in steps)/1e9,"gpu_executor_wall_ns":executor_ns,"cpu_time_ns":cpu_time,"decode_ready_stall_counts":dict(sorted(stalls.items())),"decode_ready_stall_ns":dict(sorted(stall_ns.items())),"decode_ready_stall_lane_seconds":sum(stall_ns.values())/1e9,"admission_blocker_counts":dict(sorted(blockers.items())),"admission_blocker_ns":dict(sorted(blocker_ns.items())),"kv_samples":kv_samples,"kv_utilization_fraction":dist((1-s["free"]/max(1,s["free"]+s["fragmentation"]+s["largest"])) for s in kv_samples),"kv_fragmentation_tokens":dist(s["fragmentation"] for s in kv_samples),"finish_reasons":dict(sorted(collections.Counter(r["finish"] for r in requests).items())),"failures":sum(r["finish"] in ("failed","incomplete") for r in requests),"cancellations":sum(r["cancelled"] for r in requests),"context_reserved_tokens":sum(r["reserved"] for r in requests),"context_consumed_tokens":sum(len(r["tokens"])+r["completion"] for r in requests),"reservation_waste_tokens":sum(max(0,r["reserved"]-len(r["tokens"])-r["completion"]) for r in requests),"output_cap_tokens":sum(r["cap"] for r in requests),"actual_output_tokens":generated,"cancellation_cleanup_ns":dist(max(0,r["release"]-r["end"]) for r in requests if r["cancelled"])}
    measured["kv_utilization_fraction"]=dist((1-s["free"]/max(1,s["total"])) for s in kv_samples)
    all_errors=errors+completeness
    return {"schema":"light-analysis-1.1.0","measured":measured,"prefix_cache_estimates":policies,"counterfactual_estimates":counterfactuals,"completeness":{"errors":all_errors,"error_count":len(all_errors),"valid_event_fraction":len(events)/(len(events)+len(errors)) if events or errors else 0,"required_lifecycle_events":list(required)}}

def markdown(report: dict[str, Any]) -> str:
    m=report["measured"]; p=report["prefix_cache_estimates"][0]; c=report["completeness"]
    return f"""# Light workload analysis\n\n## Measured results\n\n- Sessions: {m['sessions']}; requests: {m['requests']}; events: {m['events']}\n- Process wall time: {m['process_wall_ns']/1e9:.6f} s; unattributed: {m['process_wall_decomposition']['unattributed_fraction']:.2%}\n- Throughput: {m['throughput_requests_per_s']:.3f} requests/s, {m['generated_tokens_per_s']:.3f} generated tokens/s\n- TTFT p50/p95: {m['ttft_ns']['p50']/1e6:.3f}/{m['ttft_ns']['p95']/1e6:.3f} ms\n- Latency p50/p95: {m['latency_ns']['p50']/1e6:.3f}/{m['latency_ns']['p95']/1e6:.3f} ms\n- Decode useful/physical tokens: {m['useful_tokens']}/{m['physical_tokens']} (padding {m['padding_fraction']:.2%})\n- Admission blockers: {json.dumps(m['admission_blocker_counts'],sort_keys=True)}\n\n## Prefix-cache estimate ({p['policy']})\n\n- Exact matched tokens: {p['exact_matched_tokens']} of {p['eligible_prompt_tokens']} eligible\n- Recoverable prompt fraction: {p['recoverable_prompt_token_fraction']:.2%}\n- Request/token hit rate: {p['request_hit_rate']:.2%}/{p['token_hit_rate']:.2%}\n- Estimated measured-prefill wall time avoidable: {p['estimated_prefill_wall_ns_avoidable']/1e6:.3f} ms\n- Evictions: {p['evictions']}; working set: {p['working_set_pages']} pages\n\n## Counterfactuals\n\nAll counterfactual values are estimates, not measured results. See JSON for assumptions and per-request hit/miss traces.\n\n## Telemetry consistency\n\n- Errors: {c['error_count']}\n""" + ("\n".join(f"- {x}" for x in c["errors"]) if c["errors"] else "- No detected consistency errors") + "\n"

def main(argv: list[str]|None=None) -> int:
    numbers=lambda value:[int(x) for x in value.split(',') if x]
    ap=argparse.ArgumentParser(); ap.add_argument("logs",nargs='+'); ap.add_argument("--json",required=True); ap.add_argument("--report",required=True); ap.add_argument("--html"); ap.add_argument("--page-size",type=int,default=512); ap.add_argument("--cache-bytes",type=int,default=512*1024*1024); ap.add_argument("--cache-alternatives",type=numbers,default=None); ap.add_argument("--kv-bytes",type=int,default=544); ap.add_argument("--recurrent-bytes",type=int,default=0); ap.add_argument("--max-entries",type=int,default=100000); ap.add_argument("--pin-active",action="store_true"); ap.add_argument("--persist-idle",action="store_true"); ap.add_argument("--no-exact",action="store_true"); ap.add_argument("--reservation-tranches",type=numbers,default=[256,512,1024]); ap.add_argument("--kv-capacities",type=numbers,default=[131072,262144,524288]); ap.add_argument("--lane-caps",type=numbers,default=[1,4,8]); ap.add_argument("--batch-delays",type=numbers,default=[0,1000000,2000000,5000000])
    args=ap.parse_args(argv); events,errors=read_events(args.logs); report=analyze(events,errors,args)
    pathlib.Path(args.json).write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8"); md=markdown(report); pathlib.Path(args.report).write_text(md,encoding="utf-8")
    if args.html: pathlib.Path(args.html).write_text("<!doctype html><meta charset=utf-8><pre>"+html.escape(md)+"</pre>\n",encoding="utf-8")
    print(f"analyzed events={len(events)} errors={report['completeness']['error_count']} json={args.json} report={args.report}")
    return 0 if report["completeness"]["error_count"]==0 else 1
if __name__=="__main__": raise SystemExit(main())
