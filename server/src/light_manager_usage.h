#ifndef LIGHT_MANAGER_USAGE_H
#define LIGHT_MANAGER_USAGE_H
#include "json.hpp"
#include <string>
#include <string_view>
#include <stdexcept>

namespace light_manager {
inline nlohmann::json guidance(const std::string &code, int status) {
  std::string action;
  bool retry = false;
  if (code == "engine_unloaded") action = "The model is unloaded. Health and metrics polls NEVER start it. Submit your actual POST /v1/chat/completions or POST /v1/generate request to start loading, then retry that request after Retry-After.";
  else if (code == "engine_loading") { action = "Model startup is in progress or has been requested. Retry the original inference request after 5 seconds, for up to 190 seconds. Requests rejected with 503 are not saved or replayed. Check GET /manager/status if startup does not finish."; retry = true; }
  else if (code == "gaming_active") action = "Wait until all detected games exit and the game exit cooldown ends. Then submit a new inference request. GET /manager/status lists games and state.";
  else if (code == "manually_paused") action = "Ask the operator to select Resume in the Light tray menu or POST /manager/resume from localhost. Resume does not load the model; submit a new inference request afterward.";
  else if (code == "engine_faulted") action = "Read GET /manager/status, especially last_startup_error and circuit_open. A controlled GPU-pressure exit is requeued automatically by the manager; wait up to 60 seconds and watch state before intervening. For any other fault, inspect light/logs/manager.jsonl and the latest managed-engine log, resolve the cause, then use local POST /manager/retry. Do not retry indefinitely.";
  else if (code == "engine_stopping") action = "Wait for GET /manager/status to leave stopping. Follow its next_action before submitting new work. Interrupted work is not replayed.";
  else if (code == "request_cancelled") action = "This request was cancelled; partial output is not a completed result. Check GET /manager/status for gaming, pause, or shutdown. After the block clears, submit new work only if still needed. Never treat a stream error or disconnect as success.";
  else if (code == "request_not_found") action = "Use the request_id returned by the current engine generation. Old IDs expire when the engine unloads or restarts. Do not retry an old ID; submit new work only if its result is still needed.";
  else if (code == "local_control_only") action = "This control is restricted to localhost. Ask the operator to use the Light tray menu or call this endpoint on 127.0.0.1. Remote inference clients must use the public inference routes.";
  else if (code == "model_listing_unavailable") action = "This service does not implement GET /v1/models. Configure model Qwen3.8-27B explicitly and disable mandatory model discovery. Read GET /docs for supported requests.";
  else if (code == "upload_storage_unavailable") action = "Ask the operator to check free disk space and write access to light/logs. Retry only after storage is repaired.";
  else if (code == "gpu_capacity_unavailable") action = "Check GET /health and GET /manager/status. Release other GPU workloads and reduce concurrent requests or context size. Retry only after readiness recovers; ask the operator to inspect memory diagnostics if the failure persists.";
  else if (code == "manager_busy") { action = "The manager has reached its concurrent connection limit. Wait for a slot and retry after 5 seconds. To queue native completions without holding a connection during generation, POST /v1/generate with wait:false, then poll GET /v1/requests/{request_id}."; retry = true; }
  else if (status == 429) { action = "Light cannot accept this submission. A full waiting queue returns HTTP 429. Wait 5 seconds before retrying, with a bounded retry deadline."; retry = true; }
  else if (status == 404 || status == 405) action = "Check the HTTP method and path against GET /docs. Use POST /v1/chat/completions for chat. Correct the route before retrying.";
  else if (status == 400 || status == 413 || status == 422) action = "Correct the request using the error message and GET /docs. Use valid JSON, supported fields, and the documented size/context limits. Do not retry the unchanged request.";
  else if (status == 401 || status == 403) action = "Check the error message and authentication or endpoint access requirements in GET /docs. Ask the operator to correct access before retrying.";
  else if (status == 503 || status == 502 || status == 504) { action = "Read GET /manager/status and GET /health. If loading, wait 5 seconds and retry within a 190-second deadline. For gaming, pause, or a fault, follow the state instructions instead. Preserve the error and ask the operator to inspect logs if it persists."; retry = true; }
  else action = "Preserve the error, request ID, and timestamp. Check GET /manager/status and GET /docs. Ask the operator to inspect the latest managed-engine log before repeating a persistent failure. Do not treat partial output as success.";
  return {{"next_action", action}, {"retryable", retry}, {"retry_after_seconds", retry ? 5 : 0}, {"documentation_url", "/docs"}, {"status_url", "/manager/status"}};
}

inline std::string state_code(const std::string &state) {
  if (state == "unloaded") return "engine_unloaded";
  if (state == "loading") return "engine_loading";
  if (state == "gaming_blocked") return "gaming_active";
  if (state == "manually_paused") return "manually_paused";
  if (state == "stopping") return "engine_stopping";
  if (state == "faulted") return "engine_faulted";
  return "engine_unavailable";
}

inline void explain(nlohmann::json &body, int status, const std::string &fallback = "request_failed") {
  std::string code = fallback;
  if (body.contains("error") && body["error"].is_object()) {
    auto &e = body["error"];
    if (e.contains("code") && e["code"].is_string()) code = e["code"];
    if (e.value("message", std::string()) == "gpu_capacity_unavailable") code = "gpu_capacity_unavailable";
  }
  body["guidance"] = guidance(code, status);
}

// Retain at most one bounded SSE line, not the generation. Normal token lines
// are copied without JSON parsing. Error frames carry the HTTP error contract.
class stream_guidance {
  std::string line_;
  bool failed_ = false, done_ = false;
public:
  std::string feed(std::string_view data, bool end) {
    std::string result;
    for(char c : data) {
      if(failed_) break;
      line_ += c;
      if(line_.size()>65536) throw std::runtime_error("oversized upstream SSE line");
      if(c!='\n') continue;
      if(line_.rfind("data:",0)==0) {
        auto payload=line_.substr(5);
        if(payload.find("[DONE]")!=std::string::npos && payload.find_first_not_of(" \t\r\n")==payload.find("[DONE]")) done_=true;
        if(payload.find("\"error\"")!=std::string::npos) {
          auto body=nlohmann::json::parse(payload,nullptr,false);
          if(body.is_object()&&body.contains("error")) {explain(body,500);result+="data: "+body.dump()+"\n\n";failed_=true;line_.clear();break;}
        }
      }
      result+=line_;line_.clear();
    }
    if(end&&!failed_&&!done_) {
      nlohmann::json body={{"error",{{"code","upstream_stream_interrupted"},{"message","The engine stream ended before its completion marker."}}}};
      explain(body,502);result+="\nevent: error\ndata: "+body.dump()+"\n\n";failed_=true;line_.clear();
    }
    return result;
  }
};

inline constexpr const char *usage = R"DOC(LIGHT SERVICE USAGE

Read this page at GET /docs at any time, including while the engine is unloaded.
Use the same host and port as this page; the public service is on port 8081.
OpenAI client base URL: http://HOST:8081/v1. Model: Qwen3.8-27B.
Configure this model explicitly; GET /v1/models is not implemented.
Any nonempty API key is accepted by the engine; this is a trusted local service.

COLD START: IMPORTANT
GET /health is a readiness check, not a start command. It returns 503 while
unloaded. Polling it forever will NEVER load the model. GET /metrics,
GET /manager/status, and GET /docs also do not wake or keep the model loaded.
Submit your actual POST /v1/chat/completions or POST /v1/generate request.
An unloaded engine begins startup and replies 503 with Retry-After: 5.
The request is NOT saved or replayed. Retry it after 5 seconds until ready,
with a 190-second deadline. Read the response guidance on every failure.

GAMING, IDLE, AND CONTROL
Each manager unloads its worker after the configured idle interval.
Games cancel active work and block loading. After the last game exits, wait
for the configured cooldown (60 seconds by default), then submit new work.
Work is never replayed automatically.
Manual pause persists until the operator resumes. Localhost-only controls:
POST /manager/pause, POST /manager/resume, POST /manager/retry.
Resume permits future demand; Retry explicitly requests startup after a fault.
GET /manager/status gives state, games, startup errors and next_action.
POST /shutdown terminates the manager and engine. It is not an idle command.

CHAT EXAMPLE
POST /v1/chat/completions   Content-Type: application/json
{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Hello"}],"max_completion_tokens":128,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}
Set timeouts long enough
for inference; do not apply the startup deadline to a running generation.
Inkling-2-Mini accepts the lowercase strings "none", "minimal", "low", "medium", "high", "xhigh", and "max". The default is "high". Use "reasoning_effort": "none" for a direct answer or tool call with reasoning disabled. The other presets select effort levels 0.1, 0.2, 0.7, 0.9, 0.99, and 0.99 respectively. You can also send any JSON number from 0 through 0.99 inclusive. Numeric 0 selects the lowest trained effort and still permits reasoning.
Qwen3.8-27B accepts the lowercase strings "none", "minimal", "low", "medium", "high", and "xhigh". The default is "xhigh". "minimal" uses the low setting and "high" uses the xhigh setting. Numeric values and "max" return HTTP 400.
Thinking is enabled by default. Disable with reasoning_effort:"none" or the
chat_template_kwargs field shown above. Configure n=1.
Supported sampling: temperature, top_p, top_k, presence_penalty, seed.
System and developer messages can appear anywhere, including after the final
user message. Each keeps its position and boundary; leading instructions are
not merged. Qwen renders developer messages with the system role. Generated
reasoning/tool instructions use a separate leading system header. Tool calls
still require matching results when instructions appear between them.
Images: use user content parts of type text and image_url, with PNG/JPEG
data URLs. Remote image URLs are not supported. Tools: function definitions,
tool_choice auto or none, non-streaming tool calls. Forced tool choice,
streaming tool calls, response_format, custom stop, and logprobs unsupported.
Defaults: 8 MiB JSON body, four images, 16 MiB decoded bytes per image,
32 Mi pixels per image, 4096 visual tokens. Actual context capacity is in
GET /health max_context_tokens. Prompt, image and output tokens share it.

STREAMING AND ASYNC
stream:true returns SSE. Success ends with data: [DONE]; errors or disconnects
are failures even after HTTP 200. Preserve error details and discard partial
output as a completed result. Follow the response Link/X-Light-Next-Action
headers and this page if the connection closes before an error can be sent.
POST /v1/generate accepts raw prompts. Example:
{"prompt":"Hello","max_generated_tokens":8,"total_context_tokens":512,"wait":false}
Poll GET /v1/requests/{request_id}; cancel DELETE /v1/requests/{request_id}.
Use the ID returned by the manager. IDs expire on engine unload/restart.

REQUEST PRIORITY
Ordinary decoding supports eight active requests. DFlash can use fewer lanes.
With eight decoding, a ninth submission can queue. When the waiting queue
fills (default 1024), native and non-streaming chat submissions receive HTTP
429. Streaming chat reports this scheduling failure in the SSE stream.
Both submission endpoints accept priority, an integer from 0 (default) through
4294967295. Higher numbers run first. Equal priorities keep original FIFO
order. A smaller request can start when a higher-ranked waiter cannot fit in
free KV. If no waiter fits, lower-priority decoding can pause and resume at an
executor boundary. The request ID, output history, and stream stay intact.
GET /v1/requests lists active work and waiters with priority and queue_position
(1 is first). Send a distinct X-Request-ID and match it to client_request_id in the list.
Completion responses do not guarantee an echo of the caller's header.
PATCH /v1/requests/{request_id} with {"priority":50} to change a live request.
Use the numeric request_id from the list or the native async submission.
Light accepts up to 1024 waiting requests. At 12 concurrent inference
connections, wait for a slot before submitting more work. Native wait:false
releases the connection after acceptance and returns a request_id to poll.

ERROR CONTRACT
Unsuccessful HTTP replies include guidance.next_action, retryable,
retry_after_seconds, documentation_url and status_url, plus original errors
where available. All responses link to this page. Retryable means bounded
retry may help; check state instructions before retrying. No automatic replay.
400/413/422: correct JSON, unsupported fields or size/context limits first.
401/403: correct access; local controls require the operator on localhost.
404/405: correct method/path or stale request ID. Model discovery is unsupported.
429: a full waiting queue rejects new submissions. Retry after 5 seconds.
503 unloaded/loading: trigger demand as above, then bounded retries.
503 gaming/paused: wait for game exit/operator resume; do not restart to bypass.
GPU capacity: release competing GPU work, reduce concurrency/context, check
readiness. Persistent faults: preserve request ID/error/time; ask the operator
to inspect manager.jsonl and the latest engine log in the configured log directory.
Controlled GPU-pressure exits are requeued once by the manager after bounded
backoff. Three startup failures can open a circuit requiring operator intervention.

DFLASH CONTROL (localhost, ready backend)
GET /manager/dflash reports loaded, mode, enabled, pending, and switches.
POST /manager/dflash with {"mode":"auto"}, {"mode":"on"}, or {"mode":"off"}.
202 acknowledges the requested mode; read again to confirm the actual state.
Auto uses DFlash until more than four runnable requests wait, then batches up
to eight requests until the workload drains. On waits for existing regular
requests to finish. Off applies at the next executor boundary. No reload.
The draft stays in GPU memory. A backend restart restores its startup mode.

METRICS
MEMORY PROFILES (localhost only)
GET /manager/memory reports requested/applied policy, pending transition,
effective context, and pool capacity. POST /manager/memory accepts:
{"profile":"shared","max_context_tokens":81920,"headroom_mib":2048}
The shared profile reserves space for d1 GPU overflow. The completions profile keeps d1 on CPU.
CPU is the default for decisions. The GPU helper can start when waiting CPU work exceeds five seconds.
Context bounds are 256-aligned from 2048 to 200704. The minimum defaults to 2048.
Headroom is 1024..16384 MiB. Changes persist across restarts, close new
admissions, drain current work, and reload resident engines. POST returns
202; read GET and health to confirm readiness. Cold engines stay unloaded.
Both managers must use the same memory_policy_file. GPU startups serialize.
Shared Inkling reserves d1 capacity even while d1 is unloaded. Read /health for the current pool.
Existing pressure handling drains/restarts Light with a smaller safe pool.

GET /metrics includes the last engine snapshot; inspect engine_snapshot_stale,
engine_snapshot_age_ms, engine_snapshot_utc and engine_snapshot_generation.
Poll every 250 ms. Use fresh samples for the diagnostics panel. Display
worker_phase, queue_depth, admitted and request_states.prefilling/decoding.
occupied_lanes and request_concurrency give occupancy and lane capacity.
completion_tokens_per_second measures output over shared wall time, including
reasoning. throughput_window_ms gives the interval.
decode_tokens_per_second measures recent output per second spent in decode.
decode_sample_age_ms is the age of the most recent measured decode work at
the snapshot. Both fields are null when there is no recent decode measurement.
For averages between fresh samples of the same generation, divide counter
changes by the corresponding elapsed time. Use generated_tokens and
prefill_evaluated_tokens with engine_snapshot_monotonic_ms for wall rates.
Use decode_output_tokens with decode_elapsed_ns for decode speed. For prefill
cache hit fraction, divide the change in prefill_reused_tokens by the change
in the sum of prefill_reused_tokens and prefill_evaluated_tokens.
kv_used_tokens, kv_free_tokens and kv_total_tokens describe the scheduler pool.
GET /v1/requests lists the phase and queue position of individual requests.
Successful health checks show readiness, not a guarantee every prompt succeeds.
)DOC";
} // namespace light_manager
#endif
