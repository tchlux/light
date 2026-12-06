# Typed decisions

Send `POST /v1/decide` to the [Light server](SERVER.md). The `state` contains the material to score. Each question has a caller-chosen name and a type. The request can also include local image or video data URLs. For a typical choice:

```json
{
  "id": "invoice-41",
  "state": "My invoice contains a duplicate charge. Please refund the second charge.",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this request?",
      "criteria": {"billing": "Invoices and refunds", "technical": "Software faults"}
    }
  }
}
```

Answers are keyed by the submitted names. The worker returns calibrated probabilities or typed values with input usage, execution device, and queue time. d1 generates zero output tokens. The typed contract includes `choice`, `noul`, `score`, and extraction and localization questions. See the request fixtures in `d1/qualify.py` and `d1/tests/engine_contract.py`.

The default worker runs on CPU, including for a single long request. GPU assistance becomes eligible when the estimated CPU time for **waiting** work exceeds five seconds by default. Set `decision_gpu_queue_ms` in the [GPU priority policy](SERVER.md#gpu-priority) to change the threshold. The CPU continues serving while the GPU starts or is unavailable. The GPU worker exits after its work drains when the queue no longer needs help.

The held-out evaluator accepts an external file through `--input`. To run the multimodal qualification with the fixed cat-count and localization expectations, set `LIGHT_D1_TEST_IMAGE` to the matching local test image.
