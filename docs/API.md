# Chat and generation

Send JSON to `POST /v1/chat/completions` on port 8081. Omit `model` to use Inkling 2 Mini. To select Qwen, send `"model": "Qwen3.8-27B"`. Each model accepts messages, a completion limit, sampling parameters, PNG or JPEG data URLs, and function tools.

```json
{
  "model": "Inkling-2-Mini",
  "messages": [{"role": "user", "content": "What is 17 times 24?"}],
  "reasoning_effort": "none",
  "max_completion_tokens": 32,
  "temperature": 0
}
```

Set `stream: true` for server-sent events. A successful stream ends with `data: [DONE]`. Use `stream_options: {"include_usage": true}` to read the final completion token count. With tools, return results in tool messages that use the matching `tool_call_id`.

| Model | Reasoning effort |
| --- | --- |
| Inkling | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0 to 0.99. Default `high`. |
| Qwen | `none`, `minimal`, `low`, `medium`, `high`, or `xhigh`. Default `xhigh`. |

Use `none` for direct answers. Sampling accepts `temperature`, `top_p`, `top_k`, `presence_penalty`, and `seed`. A per-request integer `priority` defaults to 0. A higher priority runs first when the request fits the available context.

Use `POST /v1/generate` for raw-prompt generation. Set `wait: false` to return a request ID, and poll `GET /v1/requests/{id}`. List active and queued requests with `GET /v1/requests`. Use `PATCH /v1/requests/{id}` with `{"priority": 50}` to change priority or `DELETE /v1/requests/{id}` to cancel. Request IDs are scoped to a worker generation.

On a loaded Qwen worker, a local operator can query `GET /manager/dflash` and use `POST /manager/dflash` with `{"mode": "auto"}`, `"on"`, or `"off"`. A successful POST schedules the mode change. Poll the GET route to confirm the applied mode.
