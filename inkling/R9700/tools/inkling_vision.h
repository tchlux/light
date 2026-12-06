#pragma once
#include "inkling_chat.h"
#include "light_serial_gate.h"
#include "mtmd.h"
#include "stb/stb_image.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <list>
#include <memory>
#include <string_view>

namespace inkling {
struct vision_error : std::runtime_error {
  int status;
  vision_error(int status, const char *message) : std::runtime_error(message), status(status) {}
};
struct image_span {
  size_t begin;
  std::shared_ptr<const std::vector<float>> embedding;
};
struct vision_input {
  std::vector<image_span> spans;
  size_t positions = 0, count = 0;
  uint64_t decode_ns = 0, preprocess_ns = 0, encode_ns = 0;
  std::atomic<uint64_t> prefill_ns{0};
  std::shared_ptr<void> admission;
  void release() { spans.clear(); admission.reset(); }
};

inline std::vector<uint8_t> image_bytes(std::string_view input) {
  constexpr size_t max_bytes = 16u << 20;
  bool png = false, jpeg = false;
  if (input.substr(0, 5) == "data:") {
    auto comma = input.find(',');
    auto media = input.substr(0, comma);
    png = media == "data:image/png;base64";
    jpeg = media == "data:image/jpeg;base64";
    require(comma != input.npos && (png || jpeg), "Expected a PNG or JPEG Base64 data URL");
    input.remove_prefix(comma + 1);
  }
  require(!input.empty() && input.size() % 4 == 0 && input.size() <= (max_bytes+2)/3*4,
          "Invalid or oversized Base64 image");
  static const auto alphabet = [] {
    std::array<int,256> a;
    a.fill(-1);
    std::string digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) a[uint8_t(digits[i])] = i;
    return a;
  }();
  size_t padding = (input.back() == '=') + (input[input.size()-2] == '=');
  size_t size = input.size()/4*3 - padding;
  require(size <= max_bytes && size >= 3, "Invalid image size");
  std::vector<uint8_t> bytes;
  bytes.reserve(size);
  unsigned bits = 0, n = 0;
  for (char c : input.substr(0, input.size()-padding)) {
    int digit = alphabet[uint8_t(c)];
    if (digit < 0) throw std::invalid_argument("Invalid Base64 image");
    bits = bits*64 + unsigned(digit);
    n += 6;
    if (n >= 8) { n -= 8; bytes.push_back(uint8_t(bits >> n)); }
  }
  require(input.substr(input.size()-padding).find_first_not_of('=') == input.npos &&
          (bits & ((1u << n)-1)) == 0, "Invalid Base64 image padding");
  const bool is_png = bytes.size() >= 8 && !std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8);
  const bool is_jpeg = bytes[0] == 255 && bytes[1] == 216 && bytes[2] == 255;
  require((is_png && !jpeg) || (is_jpeg && !png), "Expected PNG or JPEG bytes matching the media type");
  return bytes;
}

class vision_encoder {
  using tick = std::chrono::steady_clock;
  static uint64_t elapsed(tick::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(tick::now()-t).count();
  }
  struct entry {
    std::vector<uint8_t> bytes;
    std::shared_ptr<const std::vector<float>> embedding;
    size_t size() const { return bytes.size() + embedding->size()*sizeof(float); }
  };
  mtmd::context_ptr context;
  light_serial_gate gate{8};
  std::list<entry> cache;
  static constexpr size_t cache_limit = 256u << 20;
  std::atomic<int> outstanding{0};
  std::atomic<size_t> pending_bytes{0};
  std::atomic<size_t> resident{0};
  std::atomic<uint64_t> hits{0}, misses{0}, encoded_ns{0}, visual_rows{0};
  using embedding_ptr = std::shared_ptr<const std::vector<float>>;

  embedding_ptr project(mtmd_bitmap *bitmap, vision_input &input) {
    auto start = tick::now();
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    const mtmd_input_part part{nullptr, bitmap};
    const mtmd_input_part *parts[] = {&part};
    require(mtmd_tokenize_from_parts(context.get(), chunks.get(), parts, 1, false) == 0, "Image preprocessing failed");
    input.preprocess_ns += elapsed(start);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
      auto *chunk = mtmd_input_chunks_get(chunks.get(), i);
      if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
      size_t rows = mtmd_input_chunk_get_n_tokens(chunk);
      require(rows && rows <= 4096, "Image exceeds 4096 visual positions");
      start = tick::now();
      if (mtmd_encode_chunk(context.get(), chunk) != 0)
        throw vision_error(503, "Inkling vision encoder failed");
      const float *data = mtmd_get_output_embd(context.get());
      require(data != nullptr, "Missing image embedding");
      auto output = std::make_shared<std::vector<float>>(data, data + rows*width);
      require(std::all_of(output->begin(), output->end(), [](float x){return std::isfinite(x);}),
              "Invalid vision projector output");
      input.encode_ns += elapsed(start);
      return output;
    }
    throw std::invalid_argument("Projector produced no image positions");
  }
  embedding_ptr encode(const std::string &url, vision_input &input) {
    auto start = tick::now();
    auto bytes = image_bytes(url);
    auto found = std::find_if(cache.begin(), cache.end(), [&](const entry &e){ return e.bytes == bytes; });
    if (found != cache.end()) {
      ++hits;
      cache.splice(cache.begin(), cache, found);
      return cache.front().embedding;
    }
    ++misses;
    int w = 0, h = 0, channels = 0;
    require(stbi_info_from_memory(bytes.data(), int(bytes.size()), &w, &h, &channels) &&
            w > 0 && h > 0 && w <= 8192 && h <= 8192 && int64_t(w)*h <= 33554432,
            "Invalid image or image dimensions exceed Light limits");
    std::unique_ptr<uint8_t, decltype(&stbi_image_free)> rgb(
      stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &h, &channels, 3), stbi_image_free);
    require(rgb != nullptr, "Cannot decode image pixels");
    mtmd::bitmap_ptr bitmap(mtmd_bitmap_init(w, h, rgb.get()));
    rgb.reset();
    input.decode_ns += elapsed(start);
    auto output = project(bitmap.get(), input);
    cache.push_front({std::move(bytes), output});
    resident += cache.front().size();
    while (resident > cache_limit) { resident -= cache.back().size(); cache.pop_back(); }
    return output;
  }
public:
  std::atomic<int> preparing{0};
  int width = 0;
  std::string artifact;
  void load(const std::string &path, llama_model *model) {
    if (path.empty()) return;
    auto params = mtmd_context_params_default();
    params.use_gpu = true;
    params.n_threads = 4;
    params.image_max_tokens = 4096;
    params.warmup = true;
    context.reset(mtmd_init_from_file(path.c_str(), model, params));
    require(context && mtmd_support_vision(context.get()), "Cannot load matching Inkling vision projector");
    width = llama_model_n_embd_inp(model);
    require(width == 2304, "Unexpected Inkling embedding width");
    // Execute the largest admitted graph before the language arena samples free VRAM.
    constexpr int side = 64 * 40; // 20-pixel patches merged 2x2
    std::vector<uint8_t> pixels(side*side*3, 0);
    mtmd::bitmap_ptr warm(mtmd_bitmap_init(side, side, pixels.data()));
    vision_input sample;
    require(project(warm.get(), sample)->size() == size_t(4096)*width, "Inkling vision warmup shape mismatch");
    artifact = path;
  }
  void close() { context.reset(); }
  json metrics() const {
    return {{"vision_cache_hits",hits.load()}, {"vision_cache_misses",misses.load()},
            {"vision_cache_resident_bytes",resident.load()}, {"vision_encode_ns",encoded_ns.load()},
            {"vision_visual_positions",visual_rows.load()}, {"vision_outstanding_requests",outstanding.load()},
            {"vision_pending_embedding_bytes",pending_bytes.load()}};
  }
  template<class Tokenize>
  void prepare(const std::string &prompt, const std::vector<std::string> &urls,
               std::vector<int> &tokens, vision_input &input, Tokenize tokenize) {
    if (!context) throw vision_error(422, "Inkling vision requires its matching --mmproj");
    struct preparation {
      std::atomic<int> &count;
      explicit preparation(std::atomic<int> &n) : count(n) { ++count; }
      ~preparation() { --count; }
    } in_progress(preparing);
    const std::string_view marker = image_placeholder;
    size_t pos = 0;
    std::vector<size_t> offsets;
    for (size_t at; (at = prompt.find(marker,pos)) != prompt.npos; pos = at+marker.size())
      offsets.push_back(at);
    if (offsets.size() != urls.size()) throw vision_error(422, "Image count must match image placeholders");
    auto lock = gate.acquire(std::chrono::seconds(120));
    if (!lock || outstanding >= 32) throw vision_error(503, "Inkling image queue is full");
    auto append = [&](const std::string &s) {
      auto ids = tokenize(s); tokens.insert(tokens.end(), ids.begin(), ids.end());
    };
    pos = 0;
    for (size_t i = 0; i < urls.size(); ++i) {
      append(prompt.substr(pos, offsets[i]-pos));
      auto embedding = encode(urls[i], input);
      size_t rows = embedding->size()/width;
      input.spans.push_back({tokens.size(),std::move(embedding)});
      tokens.insert(tokens.end(), rows, LLAMA_TOKEN_NULL);
      input.positions += rows;
      pos = offsets[i] + marker.size();
    }
    append(prompt.substr(pos));
    const size_t bytes = input.positions * width * sizeof(float);
    if (pending_bytes.load() + bytes > (512ull << 20)) throw vision_error(503, "Inkling image prefill queue is full");
    ++outstanding;
    pending_bytes += bytes;
    input.admission = std::shared_ptr<void>(this, [this, bytes](void*){ pending_bytes -= bytes; --outstanding; });
    input.count = urls.size();
    encoded_ns += input.encode_ns;
    visual_rows += input.positions;
  }
};
} // namespace inkling
