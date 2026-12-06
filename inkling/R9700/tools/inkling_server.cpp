#include "httplib.h"
#include "inkling_engine.h"
#include <ctime>
#include <filesystem>
using namespace inkling;
namespace {
constexpr const char *model_id = "Inkling-2-Mini";
bool matches(const std::string &s) {
  return s == model_id || s == "inkling-mini" || s == "inkling-2-mini";
}
void reply(httplib::Response &r, const json &v, int status = 200) {
  r.status = status;
  r.set_content(v.dump(-1, ' ', false, json::error_handler_t::replace),
                "application/json");
}
json envelope(const job &j, bool stream) {
  return {{"id", "chatcmpl-" + std::to_string(j.id)},
          {"object", stream ? "chat.completion.chunk" : "chat.completion"},
          {"created", j.created},
          {"model", model_id}};
}
json chunk(const job &j, json delta, json reason = nullptr) {
  auto e = envelope(j, true);
  e["choices"] = json::array(
      {{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", reason}}});
  return e;
}
void stream_job(httplib::Response &res, const job_ptr &j, bool usage) {
  res.set_header("Cache-Control", "no-cache");
  res.set_chunked_content_provider(
      "text/event-stream",
      [j, usage](size_t offset, httplib::DataSink &sink) {
        auto send = [&](const json &data) {
          auto line =
              "data: " +
              data.dump(-1, ' ', false, json::error_handler_t::replace) +
              "\n\n";
          return sink.write(line.data(), line.size());
        };
        if (offset == 0 && !send(chunk(*j, {{"role", "assistant"}})))
          return false;
        std::unique_lock<std::mutex> l(j->lock);
        j->changed.wait_for(
            l, 100ms, [&] { return j->terminal || !j->deltas.empty(); });
        std::vector<json> copy;
        copy.swap(j->deltas);
        bool done = j->terminal;
        auto terminal =
            j->state == "completed"
                ? chunk(*j, json::object(), j->finish)
                : json{{"error",
                        {{"code", j->state},
                         {"message", j->error.empty() ? j->state : j->error}}}};
        json totals = done ? j->usage() : json(nullptr);
        l.unlock();
        for (const auto &d : copy)
          if (!send(chunk(*j, d)))
            return false;
        if (done) {
          if (!send(terminal))
            return false;
          if (usage) {
            auto e = envelope(*j, true);
            e["choices"] = json::array();
            e["usage"] = totals;
            if (!send(e))
              return false;
          }
          if (!sink.write("data: [DONE]\n\n", 14))
            return false;
          sink.done();
        } else if (copy.empty() && !sink.write(": keep-alive\n\n", 14))
          return false;
        return true;
      },
      [j](bool) {
        std::lock_guard<std::mutex> l(j->lock);
        if (!j->terminal)
          j->cancelled = true;
      });
}
bool await_result(const httplib::Request &req, httplib::Response &res, const job_ptr &j,
                  std::unique_lock<std::mutex> &l) {
  while (!j->terminal) {
    if (req.is_connection_closed && req.is_connection_closed()) {
      j->cancelled = true;
      return false;
    }
    j->changed.wait_for(l, 100ms);
  }
  if (j->state != "completed") {
    reply(res, {{"error", {{"code", j->state}, {"message", j->error}}}}, 503);
    return false;
  }
  return true;
}
void score(engine &eng, const httplib::Request &req, httplib::Response &res) {
  const auto body = json::parse(req.body);
  require(body.is_object(), "Expected JSON object");
  for (auto it = body.begin(); it != body.end(); ++it)
    require(it.key() == "text" || it.key() == "prefix" || it.key() == "model" || it.key() == "priority",
            "Unsupported score field " + it.key());
  require(matches(body.value("model", std::string(model_id))), "Unknown model");
  const auto &text = body.at("text").get_ref<const std::string &>();
  auto j = std::make_shared<job>();
  j->client = req.get_header_value("X-Request-ID");
  j->scoring = true;
  j->cache_prompt = false;
  j->priority = priority_of(body.value("priority", json(0)));
  j->prompt = eng.tokenize(body.value("prefix", std::string()), false);
  j->score_begin = static_cast<int>(j->prompt.size());
  auto tokens = eng.tokenize(text, false);
  require(j->prompt.size() + tokens.size() <= static_cast<size_t>(eng.api_capacity),
          "Score input exceeds the context limit");
  json rows = json::array();
  size_t offset = 0;
  for (int token : tokens) {
    auto piece = eng.piece(token);
    require(text.compare(offset, piece.size(), piece) == 0, "Token bytes differ from source");
    rows.push_back({{"id", token}, {"start_byte", offset}, {"end_byte", offset + piece.size()},
                    {"probability", nullptr}});
    offset += piece.size();
  }
  require(offset == text.size(), "Incomplete token byte mapping");
  j->prompt.insert(j->prompt.end(), tokens.begin(), tokens.end());
  if (!tokens.empty() && j->prompt.size() > 1) {
    j->requested = j->ceiling = static_cast<int>(j->prompt.size());
    j->observed_probs.resize(tokens.size());
    eng.submit(j);
    std::unique_lock<std::mutex> lock(j->lock);
    if (!await_result(req, res, j, lock)) return;
    auto probs = std::move(j->observed_probs);
    lock.unlock();
    for (size_t i = j->score_begin ? 0 : 1; i < probs.size(); ++i) rows[i]["probability"] = probs[i];
  }
  reply(res, {{"model", model_id}, {"tokens", std::move(rows)}, {"usage", j->usage()}});
}
void submit(engine &eng, const httplib::Request &req, httplib::Response &res) {
  auto body = json::parse(req.body);
  bool chat = req.path == "/v1/chat/completions",
       raw = req.path == "/completion";
  require(body.is_object(), "Expected JSON object");
  require(matches(body.value("model", std::string(model_id))), "Unknown model");
  require(body.value("n", 1) == 1,
          "Only one completion per request is supported");
  for (auto key : {"stop", "logprobs", "response_format", "audio",
                   "reasoning_budget"})
    require(!body.contains(key) || body[key].is_null(),
            std::string("Unsupported field ") + key);
  require(body.value("frequency_penalty", 0.) == 0,
          "Frequency penalty is unsupported");
  auto j = std::make_shared<job>();
  j->client = req.get_header_value("X-Request-ID");
  bool streaming = chat && body.value("stream", false);
  j->streaming = streaming;
  std::string prompt;
  std::vector<std::string> images;
  if (chat) {
    require(!body.contains("images") || body["images"].is_null(), "Use image_url content parts for chat");
    prompt = render(body, &j->direct_answer, &j->mask_thinking, &images);
    if (j->direct_answer) j->parsed.mode = output_parser::answer;
  } else if (body.at("prompt").is_string()) {
    prompt = body.at("prompt").get<std::string>();
    if (body.contains("images") && !body["images"].is_null()) {
      require(body["images"].is_array() && body["images"].size() <= 4, "Expected up to four images");
      images = body.at("images").get<std::vector<std::string>>();
    }
    const std::string marker = "<|image|>", replacement = std::string("<|content_image|>") + image_placeholder;
    if (!images.empty() || prompt.find(marker) != prompt.npos) {
      require(prompt.find(image_placeholder) == prompt.npos, "Use <|image|> for native image input");
      size_t count = 0;
      for (size_t pos = 0; (pos = prompt.find(marker,pos)) != prompt.npos; pos += replacement.size()) {
        if (++count > images.size()) throw vision_error(422, "Image count must match <|image|> markers");
        prompt.replace(pos, marker.size(), replacement);
      }
      if (count != images.size()) throw vision_error(422, "Image count must match <|image|> markers");
    }
  } else {
    require(!body.contains("images"), "Images require a prompt string with <|image|> markers");
    require(raw && body.at("prompt").is_array(), "Expected prompt string");
    for (const auto &id : body["prompt"])
      j->prompt.push_back(integer(id, 0, 200057, "Invalid input token"));
  }
  if (images.empty()) {
    if (!prompt.empty()) j->prompt = eng.tokenize(prompt);
  } else {
    eng.vision.prepare(prompt, images, j->prompt, j->images, [&](const auto &s){ return eng.tokenize(s); });
  }
  int budget = integer(body.value("total_context_tokens", json(eng.api_capacity)), 1, eng.api_capacity,
                       "Invalid context budget");
  int room = budget - (int)j->prompt.size();
  require(room > 0 && !j->prompt.empty(),
          "Prompt exceeds the available context or is empty");
  auto limit =
      body.value("max_completion_tokens",
                 body.value("max_tokens",
                            body.value("max_generated_tokens",
                                       body.value("n_predict", json(room)))));
  j->limit =
      integer(limit, 1, room, "Output allowance exceeds available context");
  j->ceiling = static_cast<int>(j->prompt.size()) + j->limit;
  j->elastic = !(body.contains("max_completion_tokens") || body.contains("max_tokens") ||
                 body.contains("max_generated_tokens") || body.contains("n_predict"));
  j->requested = j->elastic ? std::min(j->ceiling, static_cast<int>(j->prompt.size()) + 1024)
                            : (body.contains("total_context_tokens") ? budget : j->ceiling);
  j->ignore_eos = !chat && body.value("ignore_eos", false);
  j->cache_prompt = !j->images.count && body.value("cache_prompt", true);
  j->priority = priority_of(body.value("priority", json(0)));
  j->n_probs =
      integer(body.value("n_probs", json(0)), 0, 32, "Invalid n_probs");
  configure_sampler(*j, body, !chat);
  bool include_usage = body.value("stream_options", json::object())
                           .value("include_usage", false);
  bool wait = body.value("wait", false);
  eng.submit(j);
  if (streaming) {
    stream_job(res, j, include_usage);
    return;
  }
  std::unique_lock<std::mutex> l(j->lock);
  if (!chat && !raw && !wait) {
    reply(res, {{"request_id", j->id}, {"status", "accepted"}}, 202);
    return;
  }
  if (!await_result(req, res, j, l)) return;
  if (raw) {
    reply(res, {{"content", j->parsed.raw},
                {"tokens", j->generated},
                {"tokens_predicted", j->generated.size()},
                {"completion_probabilities", j->probs},
                {"tokens_evaluated", j->prompt.size()}});
    return;
  }
  if (!chat) {
    reply(res, j->summary());
    return;
  }
  auto e = envelope(*j, false);
  json msg = {{"role", "assistant"},
              {"content", j->parsed.content},
              {"reasoning_content", j->parsed.reasoning}};
  if (!j->parsed.calls.empty())
    msg["tool_calls"] = j->parsed.calls;
  e["choices"] = json::array(
      {{{"index", 0}, {"message", msg}, {"finish_reason", j->finish}}});
  e["usage"] = j->usage();
  if (j->images.count)
    e["light_metrics"] = {{"image_count", j->images.count}, {"visual_positions", j->images.positions},
                          {"text_positions", j->prompt.size()-j->images.positions},
                          {"vision_encode_ns", j->images.encode_ns}, {"multimodal_prefill_ns", j->images.prefill_ns.load()}};
  reply(res, e);
}
} // namespace
int main(int argc, char **argv) {
  try {
    std::string model, projector, logs = "logs/inkling", host = "127.0.0.1";
    int port = 8195, total = 1048576, lanes = 32, burst = 0, headroom = 1024, request_ceiling = 1048576;
    bool clone = true, shared = true;
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      if (key == "--shared-kv") {
        shared = true;
        continue;
      }
      if (key == "--reference-layout") {
        // Select the reference execution policy or fixed-slot benchmark mode.
        headroom = 0;
        shared = false;
        total = 16384;
        lanes = 8;
        continue;
      }
      if (key == "--no-prefill-clone") {
        clone = false;
        continue;
      }
      require(i + 1 < argc, "Missing option value");
      std::string v = argv[++i];
      if (key == "-m" || key == "--model")
        model = v;
      else if (key == "--mmproj") projector = v;
      else if (key == "--host")
        host = v;
      else if (key == "--port")
        port = std::stoi(v);
      else if (key == "--burst-kv-tokens")
        burst = std::stoi(v);
      else if (key == "--parallel")
        lanes = std::stoi(v);
      else if (key == "--kv-fixed-tokens")
        total = std::stoi(v);
      else if (key == "--arena-headroom-mib") headroom = std::stoi(v);
      else if (key == "--request-ceiling") request_ceiling = std::stoi(v);
      else if (key == "--telemetry-dir")
        logs = v;
      else
        throw std::invalid_argument("Unknown option " + key);
    }
    require(!model.empty() && total >= 2048 && total <= 1048576 && total % 2048 == 0,
            "Expected model and qualified KV capacity");
    require(lanes >= 1 && lanes <= max_lanes, "Invalid lane count");
    require(burst == 0 || (shared && lanes >= 32 && burst >= 2048 && burst <= 49152),
            "Invalid burst capacity");

    if (burst) {
      // Older launchers requested a burst pool. Allocate its shared replacement once.
      total = std::max(total, burst)/2048*2048;
      lanes = std::min(lanes, 32);
      headroom = 1024;
      burst = 0;
    }
    require(request_ceiling > 0 && request_ceiling <= 1048576, "Invalid request ceiling");
    require(!headroom || (shared && lanes < max_lanes && headroom >= 1024 && headroom <= 32768),
            "Invalid arena configuration");
    httplib::Server http;
    // Streaming connections outlive a decode time slice. Keep priority/cancel
    // endpoints available while every public generation connection is occupied.
    const int http_limit = std::max(lanes + 12, headroom ? 400 : 24);
    const int http_warm = std::min(http_limit, std::max(24, lanes + 4));
    http.new_task_queue = [http_warm, http_limit] { return new httplib::ThreadPool(http_warm, http_limit, 1024); };
    http.set_payload_max_length(96 * 1024 * 1024);
    require(http.bind_to_port(host, port), "Port is unavailable");
    engine eng(model, total, clone, logs, shared, lanes, headroom, request_ceiling, projector);
    http.set_exception_handler([](const auto &, auto &res,
                                  std::exception_ptr ptr) {
      try {
        std::rethrow_exception(ptr);
      } catch (const vision_error &e) {
        if (e.status == 503) res.set_header("Retry-After", "5");
        reply(res, {{"error", {{"code", e.status == 503 ? "vision_unavailable" : "invalid_image_request"},
                               {"message", e.what()}}}}, e.status);
      } catch (const std::length_error &e) {
        reply(res, {{"error", {{"code", "queue_full"}, {"message", e.what()}}}},
              429);
      } catch (const std::exception &e) {
        reply(res,
              {{"error", {{"code", "invalid_request"}, {"message", e.what()}}}},
              400);
      }
    });
    const json dflash = {{"mode", "off"},
                         {"enabled", false},
                         {"loaded", false},
                         {"request_concurrency", lanes}};
    auto draft_control = [&](const httplib::Request &r, httplib::Response &s) {
      if (r.remote_addr != "127.0.0.1" && r.remote_addr != "::1") {
        reply(s, {{"error", "local_control_only"}}, 403);
        return;
      }
      if (r.method == "GET") {
        reply(s, dflash);
        return;
      }
      const auto b = json::parse(r.body);
      require(b.is_object() && b.size() == 1 && b.contains("mode"),
              "Expected mode");
      if (b.at("mode") != "off") {
        reply(s, {{"error", "Inkling has no draft loaded"}}, 409);
        return;
      }
      reply(s, dflash, 202);
    };
    http.Get("/control/dflash", draft_control);
    http.Post("/control/dflash", draft_control);
    http.Get("/health", [&](const auto &, auto &res) {
      engine::pool_sample pool;
      { std::lock_guard<std::mutex> lock(eng.live_mutex); pool = eng.pool; }
      reply(res,
            {{"status", eng.stopping ? "degraded" : "ok"},
             {"ready", !eng.stopping},
             {"model", model_id},
             {"vision_enabled", !eng.vision.artifact.empty()},
             {"vision_artifact", eng.vision.artifact},
             {"max_context_tokens", eng.api_capacity},
             {"request_concurrency", pool.lanes},
             {"gpu_arena_bytes", eng.arena_bytes},
             {"kv_capacity_tokens", pool.total},
             {"shared_kv_backing_rows",eng.shared_backing},
             {"burst_kv_tokens", eng.burst_lanes*128},
             {"short_request_concurrency", eng.burst_lanes},
             {"shared_kv", shared},
             {"active_shared_kv",pool.shared},
             {"dflash", dflash},
             {"speculation", false},
             {"thinking_bypass", true}},
            eng.stopping ? 503 : 200);
    });
    http.Get("/metrics", [&](const auto &, auto &res) {
      auto m = eng.metrics();
      m.update(eng.vision.metrics());
      reply(res, m);
    });
    http.Get("/v1/models", [](const auto &, auto &res) {
      reply(res, {{"object", "list"},
                  {"data", json::array({{{"id", model_id},
                                         {"object", "model"},
                                         {"created", 0},
                                         {"owned_by", "local"}}})}});
    });
    http.Get("/docs", [](const auto &, auto &res) {
      res.set_content("Light Inkling-2-Mini server. Send PNG or JPEG image_url content parts with "
                      "a loaded Inkling --mmproj. POST /v1/chat/completions or "
                      "/v1/generate. Set reasoning_effort to none for direct answers. "
                      "Set chat_template_kwargs.enable_thinking to false for a direct answer when no tools are active.",
                      "text/plain");
    });
    http.Post("/v1/score", [&](const auto &r, auto &s) { score(eng, r, s); });
    http.Post("/apply-template", [](const auto &r, auto &s) {
      reply(s, {{"prompt", render(json::parse(r.body))}});
    });
    http.Post("/tokenize", [&](const auto &r, auto &s) {
      auto b = json::parse(r.body);
      reply(s, {{"tokens",
                 eng.tokenize(b.at("content").template get<std::string>(),
                              b.value("parse_special", false),
                              b.value("add_special", false))}});
    });
    for (auto path : {"/v1/chat/completions", "/v1/generate", "/completion"})
      http.Post(path, [&](const auto &r, auto &s) { submit(eng, r, s); });
    http.Get("/v1/requests", [&](const auto &, auto &s) {
      json rows = json::array();
      std::lock_guard<std::mutex> l(eng.mutex);
      auto sorted = eng.waiting;
      std::stable_sort(sorted.begin(), sorted.end(), [](auto a, auto b) {
        return a->priority > b->priority;
      });
      for (const auto &kv : eng.jobs) {
        const auto &j = kv.second;
        std::lock_guard<std::mutex> jl(j->lock);
        if (!j->terminal) {
          json row = {{"request_id", j->id},
                      {"client_request_id", j->client},
                      {"status", j->phase()},
                      {"lifecycle_status", j->state},
                      {"phase", j->phase()},
                      {"priority", j->priority},
                      {"paused", j->paused},
                      {"reserved_tokens", j->state == "running" ? j->requested : 0},
                      {"context_ceiling_tokens", j->ceiling},
                      {"generated_token_count", j->generated.size()}};
          auto it = std::find(sorted.begin(), sorted.end(), j);
          row["queue_position"] = it == sorted.end()
                                      ? json(nullptr)
                                      : json(it - sorted.begin() + 1);
          rows.push_back(std::move(row));
        }
      }
      reply(s, rows);
    });
    auto control = [&](const httplib::Request &r, httplib::Response &s) {
      std::lock_guard<std::mutex> l(eng.mutex);
      auto it = eng.jobs.find(std::stoull(r.matches[1].str()));
      if (it == eng.jobs.end()) {
        reply(s, {{"error", "request_not_found"}}, 404);
        return;
      }
      auto &j = *it->second;
      std::lock_guard<std::mutex> jl(j.lock);
      if (r.method != "GET" && (j.terminal || j.cancelled)) {
        reply(s, {{"error", "request_terminal"}}, 409);
        return;
      }
      if (r.method == "DELETE")
        j.cancelled = true;
      if (r.method == "PATCH")
        j.priority = priority_of(json::parse(r.body).at("priority"));
      reply(s, j.summary());
      eng.wake.notify_one();
    };
    std::string route = R"(/v1/requests/(\d+))";
    http.Get(route, control);
    http.Patch(route, control);
    http.Delete(route, control);
    http.Post("/shutdown", [&](const auto &r, auto &s) {
      if (r.remote_addr != "127.0.0.1" && r.remote_addr != "::1") {
        reply(s, {{"error", "local_control_only"}}, 403);
        return;
      }
      eng.shutdown();
      reply(s, {{"status", "shutting_down"}});
      http.stop();
    });
    require(http.listen_after_bind(), "HTTP listener failed");
    return eng.failures ? 1 : 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "Inkling startup: %s\n", e.what());
    return 1;
  }
}
