#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/ops/_flash_attention_forward.h>
#ifndef D1_CPU_ONLY
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime_api.h>
#endif
#include <numeric>
#include <torch/custom_class.h>
#include <vector>

using at::Tensor;
using Weights = c10::Dict<std::string, Tensor>;
using Sizes = std::vector<int64_t>;
namespace {
#ifdef D1_CPU_ONLY
// The CPU DLL links only CPU LibTorch. A GPU tensor passed through its public
// class interface must fail before any device kernel can run.
inline void *stream() { return nullptr; }
constexpr auto unavailable = [](auto...) { TORCH_CHECK(false, "GPU tensor passed to the CPU d1 engine"); };
constexpr auto conv = unavailable, norm_apply = unavailable, rotary = unavailable, unpack = unavailable,
               causal_window = unavailable;
#else
hipStream_t stream() { return c10::hip::getCurrentHIPStream().stream(); }
extern "C" void conv(const void *, const void *, void *, int, int, int, hipStream_t);
extern "C" void norm_apply(const void *, const void *, const void *, void *, int, int, int, int, hipStream_t);
extern "C" void rotary(const void *, const void *, const void *, void *, int, int, int, hipStream_t);
extern "C" void unpack(const void *, void *, int, int, const void *, const void *, int, hipStream_t);
extern "C" void causal_window(const void *, const void *, const void *, void *, int, int, int, hipStream_t);
#endif
extern "C" void cpu_gemm(const float *, const uint16_t *, uint16_t *, int, int, int, int);

Tensor project(const Tensor &x, const Tensor &weight) {
    if (weight.dim() == 2)
        return at::linear(x, weight);
    TORCH_CHECK(x.is_cpu() && weight.is_cpu() && x.dim()==2 && weight.dim()==3 &&
                weight.is_contiguous() && weight.scalar_type()==at::kBFloat16 &&
                x.size(1)==weight.size(1) && weight.size(2)==16, "Invalid d1 CPU projection");
    auto input=x.to(at::kFloat).contiguous();
    auto y=at::empty({x.size(0),weight.size(0)*16},x.options());
    cpu_gemm(input.data_ptr<float>(), static_cast<const uint16_t *>(weight.data_ptr()),
             static_cast<uint16_t *>(y.data_ptr()), x.size(0), x.size(1), y.size(1), at::get_num_threads());
    return y;
}

Tensor norm(const Tensor &x, const Tensor &weight) {
    // Preserve the release's FP32 reduction order and BF16 rounding point.
    auto scale = x.to(at::kFloat).square_().mean(-1, true).add_(1e-5).rsqrt_();
    if (x.is_cpu())
        return (x.to(at::kFloat) * scale).to(x.scalar_type()) * weight;
    auto out = at::empty(x.sizes(), x.options());
    norm_apply(x.data_ptr(), scale.data_ptr(), weight.data_ptr(), out.data_ptr(), x.numel(), weight.numel(),
               x.dim() == 3 ? x.size(1) : 1, x.stride(0), stream());
    return out;
}

Tensor expand_matrix(const Tensor &data, const Tensor &indices, const Tensor &values, int64_t base) {
    TORCH_CHECK(data.dim() == 2 && data.scalar_type() == at::kByte && data.size(1) % 3 == 0 &&
                    data.is_cuda() && indices.scalar_type() == at::kInt && values.scalar_type() == at::kBFloat16 &&
                    data.device() == indices.device() && data.device() == values.device() &&
                    indices.numel() == values.numel() && base >= 0 && base <= 240,
                "Invalid packed d1 weight");
    auto dst = at::empty({data.size(0), data.size(1) / 3 * 2}, data.options().dtype(at::kBFloat16));
    unpack(data.data_ptr(), dst.data_ptr(), dst.numel() / 2, base, indices.data_ptr(), values.data_ptr(),
           values.numel(), stream());
    return dst;
}
struct Matrix {
    Tensor data, indices, values;
    int base = 0;
    Matrix(const Weights &weights, const std::string &key) : data(weights.at(key)) {
        if (data.scalar_type() == at::kByte) {
            indices = weights.at(key + ".idx");
            values = weights.at(key + ".val");
            base = weights.at(key + ".base").item<int>();
        }
    }
    Tensor dense() const {
        if (!indices.defined())
            return data;
        return expand_matrix(data, indices, values, base);
    }
};

struct Layer {
    Tensor pre, ffn, post, post_ffn, filter, q_norm, k_norm, project, out;
    Matrix up, down;
    Layer(const Weights &w)
        : pre(w.at("operator_norm")), ffn(w.at("ffn_norm")), project(w.at("project")), out(w.at("out")),
          up(w, "up"), down(w, "down") {
        if (w.contains("post_operator_norm")) {
            post = w.at("post_operator_norm");
            post_ffn = w.at("post_ffn_norm");
        }
        if (w.contains("filter"))
            filter = w.at("filter");
        else {
            q_norm = w.at("q");
            k_norm = w.at("k");
        }
    }
    Tensor feed_forward(const Tensor &x) const {
        Tensor activated;
        {
            auto both = ::project(norm(x, ffn), up.dense());
            auto pair = both.chunk(2, -1);
            activated = at::silu(pair[0]).mul_(pair[1]);
        }
        auto value = ::project(activated, down.dense());
        return x + (post_ffn.defined() ? norm(value, post_ffn) : value);
    }
};

Tensor device_indices(const Sizes &values, const Tensor &like, at::ScalarType dtype) {
    return at::tensor(values, at::TensorOptions().dtype(at::kLong)).to(like.device(), dtype);
}
// Expand grouped keys explicitly to select the streaming CPU SDPA kernel.
// Inputs have shape [batch, heads, positions, head width].
Tensor cpu_attention(const Tensor &q, const Tensor &k, const Tensor &v, std::optional<Tensor> mask = {}) {
    auto copies = q.size(1) / k.size(1);
    return at::scaled_dot_product_attention(q, k.repeat_interleave(copies, 1),
                                            v.repeat_interleave(copies, 1), mask);
}
// One flash-attention call reads state tokens, the other reads each question
// over its state and itself. Right padding has no readers.
struct Segments {
    Tensor queries, keys, cu_q, cu_k;
    int max_q = 0, max_k = 0;
    Sizes qi, ki, q_lengths{0}, k_lengths{0};
    void append(int first, int length, int base, int prefix, int tail, int suffix) {
        for (int i = 0; i < length; ++i)
            qi.push_back(first + i);
        for (int i = 0; i < prefix; ++i)
            ki.push_back(base + i);
        for (int i = 0; i < suffix; ++i)
            ki.push_back(tail + i);
        q_lengths.push_back(q_lengths.back() + length);
        k_lengths.push_back(k_lengths.back() + prefix + suffix);
        max_q = std::max(max_q, length);
        max_k = std::max(max_k, prefix + suffix);
    }
    void upload(const Tensor &x) {
        if (qi.empty())
            return;
        queries = device_indices(qi, x, at::kLong);
        keys = device_indices(ki, x, at::kLong);
        cu_q = device_indices(q_lengths, x, at::kInt);
        cu_k = device_indices(k_lengths, x, at::kInt);
    }
    void apply(Tensor &output, const Tensor &q, const Tensor &k, const Tensor &v) const {
        if (!queries.defined())
            return;
        if (q.is_cpu()) {
            for (size_t row = 1; row < q_lengths.size(); ++row) {
                auto qs = queries.slice(0, q_lengths[row-1], q_lengths[row]);
                auto ks = keys.slice(0, k_lengths[row-1], k_lengths[row]);
                auto heads = [](Tensor t) { return t.transpose(0, 1).unsqueeze(0); };
                auto answer = cpu_attention(heads(q.index_select(0, qs)), heads(k.index_select(0, ks)),
                                            heads(v.index_select(0, ks)));
                output.index_copy_(0, qs, answer.squeeze(0).transpose(0, 1));
            }
            return;
        }
        auto value = std::get<0>(
            at::_flash_attention_forward(q.index_select(0, queries), k.index_select(0, keys),
                                         v.index_select(0, keys), cu_q, cu_k, max_q, max_k, 0, false, false));
        output.index_copy_(0, queries, value);
    }
};
struct SetPlan {
    Segments states, questions;
    int rows, width;
    SetPlan(const std::vector<Sizes> &groups, const Tensor &x)
        : rows(groups.size()), width(x.size(0) / rows) {
        bool simple = true;
        for (const auto &lengths : groups) {
            auto n = std::accumulate(lengths.begin(), lengths.end(), int64_t(0));
            TORCH_CHECK(lengths.size() >= 2 && n <= width &&
                            std::all_of(lengths.begin(), lengths.end(), [](auto v) { return v > 0; }),
                        "Invalid d1 group sizes");
            simple &= n == width && lengths.size() == 2;
        }
        if (simple)
            return;
        int base = 0;
        for (const auto &lengths : groups) {
            int n = std::accumulate(lengths.begin(), lengths.end(), 0);
            int state = lengths.size() == 2 ? n : lengths[0];
            states.append(base, state, base, n, 0, 0);
            int at = base + state;
            if (state < n)
                for (size_t i = 1; i < lengths.size(); ++i) {
                    questions.append(at, lengths[i], base, state, at, lengths[i]);
                    at += lengths[i];
                }
            base += width;
        }
        states.upload(x);
        questions.upload(x);
    }
};
using Trig = std::pair<Tensor, Tensor>;

Trig text_rope(const Tensor &x, const SetPlan &plan, bool sliding) {
    const int rotated = sliding ? 64 : 32;
    // The release creates its inverse frequencies on the host, then moves them.
    auto inv = 1.0 / at::pow(sliding ? 10000.0 : 1000000.0, at::arange(rotated, at::kFloat) / 64);
    if (rotated < 64)
        inv = at::cat({inv, at::zeros({64 - rotated}, at::kFloat)});
    auto pos = at::arange(plan.width, x.options().dtype(at::kFloat));
    if (plan.rows > 1)
        pos = pos.repeat({plan.rows});
    auto angles = pos.unsqueeze(1) * inv.to(x.device());
    return {angles.cos().to(at::kBFloat16).to(at::kFloat).unsqueeze(1),
            angles.sin().to(at::kBFloat16).to(at::kFloat).unsqueeze(1)};
}
Trig vision_rope(const Tensor &pos) {
    auto inv = 1.0 / at::pow(1000000.0, at::arange(16, at::kFloat) / 16);
    auto angles = (pos.unsqueeze(-1).to(at::kFloat) * inv.to(pos.device())).flatten(1);
    return {angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)};
}
Tensor rotate(const Tensor &projected, const Tensor &scale, int dim, const Trig &trig) {
    auto x = norm(projected.reshape({projected.size(0), -1, dim}), scale);
    if (x.is_cpu()) {
        auto halves = x.to(at::kFloat).chunk(2, -1);
        return at::cat({halves[0]*trig.first - halves[1]*trig.second,
                        halves[1]*trig.first + halves[0]*trig.second}, -1).to(x.scalar_type());
    }
    auto out = at::empty_like(x);
    rotary(x.data_ptr(), trig.first.data_ptr(), trig.second.data_ptr(), out.data_ptr(), x.numel() / 2,
           dim / 2, x.size(1), stream());
    return out;
}

Tensor sliding_attention(const Tensor &q, const Tensor &k, const Tensor &v, int64_t width) {
    TORCH_CHECK(q.is_cuda() && q.device()==k.device() && q.device()==v.device() &&
                q.scalar_type()==at::kBFloat16 && k.scalar_type()==q.scalar_type() && v.scalar_type()==q.scalar_type() &&
                q.is_contiguous() && k.is_contiguous() && q.dim()==3 && k.dim()==3 &&
                q.size(1)==16 && q.size(2)==128 && k.size(1)==4 && k.size(2)==128 && k.size(0)==q.size(0) &&
                v.sizes()==k.sizes() && v.stride(2)==1 && v.stride(1)==128 &&
                width>0 && q.size(0)>0 && q.size(0)<=8192 && q.size(0)%width==0, "Invalid d1 sliding attention");
    auto output=at::empty_like(q);
    causal_window(q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(), q.size(0), width, v.stride(0), stream());
    return output;
}

Tensor attend(const Tensor &q, const Tensor &k, const Tensor &v, bool sliding, const SetPlan &plan) {
    auto batch = [&](const Tensor &t) { return t.reshape({plan.rows, plan.width, t.size(1), t.size(2)}); };
    if (q.is_cpu() && (sliding || !plan.states.queries.defined())) {
        auto query = batch(q).transpose(1, 2), key = batch(k).transpose(1, 2), value = batch(v).transpose(1, 2);
        if (!sliding)
            return cpu_attention(query, key, value).transpose(1, 2).reshape_as(q);
        // Bound the local attention mask for the full 8192-token contract.
        auto output = at::empty_like(query);
        for (int first = 0; first < plan.width; first += 128) {
            int end = std::min(first + 128, plan.width), left = std::max(0, first - 255);
            auto distance = at::arange(first, end).unsqueeze(1) - at::arange(left, end);
            auto mask = distance.ge(0).logical_and(distance.le(255));
            output.slice(2, first, end).copy_(cpu_attention(query.slice(2, first, end),
                key.slice(2, left, end), value.slice(2, left, end), mask));
        }
        return output.transpose(1, 2).reshape_as(q);
    }
    if (sliding)
        return sliding_attention(q, k, v, plan.width);
    if (plan.states.queries.defined()) {
        auto output = at::zeros_like(q);
        plan.states.apply(output, q, k, v);
        plan.questions.apply(output, q, k, v);
        return output;
    }
    return at::scaled_dot_product_attention(batch(q).transpose(1, 2), batch(k).transpose(1, 2),
                                            batch(v).transpose(1, 2), {}, 0, false, {}, true)
        .transpose(1, 2)
        .reshape_as(q);
}

struct Frames {
    struct Run {
        int64_t count, height, width;
    };
    std::vector<Run> runs;
    explicit Frames(const Sizes &grid, int64_t rows) {
        TORCH_CHECK(!grid.empty() && grid.size() % 3 == 0, "Invalid d1 patch grid");
        int64_t total = 0;
        for (size_t i = 0; i < grid.size(); i += 3) {
            Run r{grid[i], grid[i + 1], grid[i + 2]};
            TORCH_CHECK(r.count > 0 && r.height > 0 && r.width > 0 && r.height % 2 == 0 && r.width % 2 == 0,
                        "Invalid d1 frame dimensions");
            total += r.count * r.height * r.width;
            if (!runs.empty() && runs.back().height == r.height && runs.back().width == r.width)
                runs.back().count += r.count;
            else
                runs.push_back(r);
        }
        TORCH_CHECK(total == rows, "Frame grid and patch count differ");
    }
    template <class F> Tensor each(F f) const {
        std::vector<Tensor> parts;
        int64_t start = 0;
        for (auto r : runs) {
            auto length = r.count * r.height * r.width;
            parts.push_back(f(r, start, length));
            start += length;
        }
        return parts.size() == 1 ? parts.front() : at::cat(parts);
    }
    Tensor convolve(const Tensor &p, const Tensor &kernel) const {
        auto parts = p.chunk(3, -1);
        auto gated = parts[0] * parts[2];
        auto values = each([&](Run r, int64_t start, int64_t length) {
            auto image = gated.narrow(0, start, length)
                             .view({r.count, r.height / 2, r.width / 2, 2, 2, 1024})
                             .permute({0, 5, 1, 3, 2, 4})
                             .reshape({r.count, 1024, r.height, r.width});
            auto y = at::conv2d(image, kernel, {}, {1, 1}, {1, 1}, {1, 1}, 1024);
            return y.view({r.count, 1024, r.height / 2, 2, r.width / 2, 2})
                .permute({0, 2, 4, 3, 5, 1})
                .reshape({length, 1024});
        });
        return values * parts[1];
    }
    Tensor attention(const Tensor &q, const Tensor &k, const Tensor &v) const {
        return each([&](Run r, int64_t start, int64_t length) {
            auto batch = [&](const Tensor &t) {
                return t.narrow(0, start, length)
                    .reshape({r.count, r.height * r.width, t.size(1), 64})
                    .transpose(1, 2);
            };
            auto output = q.is_cpu() ? cpu_attention(batch(q), batch(k), batch(v))
                                     : at::scaled_dot_product_attention(batch(q), batch(k), batch(v), {}, 0, false, {}, true);
            return output
                .transpose(1, 2)
                .reshape({length, 1024});
        });
    }
};

Tensor block(const Layer &layer, const Tensor &x, const Trig &trig, const SetPlan *plan, bool sliding,
             const Frames *frames) {
    const int n = x.size(0), width = x.size(1);
    auto p = project(norm(x, layer.pre), layer.project);
    Tensor mixed;
    if (layer.filter.defined() && frames) {
        mixed = frames->convolve(p, layer.filter);
    } else if (layer.filter.defined() && x.is_cpu()) {
        auto gates = p.chunk(3, -1);
        auto values = (gates[0] * gates[2]).reshape({plan->rows, plan->width, width}).transpose(1, 2);
        auto filtered = at::conv1d(values, layer.filter, {}, {1}, {6}, {1}, width);
        mixed = filtered.narrow(2, 0, plan->width).transpose(1, 2).reshape_as(x) * gates[1];
    } else if (layer.filter.defined()) {
        mixed = at::empty_like(x);
        conv(p.data_ptr(), layer.filter.data_ptr(), mixed.data_ptr(), n, width, plan->width, stream());
    } else {
        const int dim = frames ? 64 : 128;
        constexpr int kv_width = 512;
        auto q = rotate(p.narrow(1, 0, width), layer.q_norm, dim, trig);
        auto k = rotate(p.narrow(1, width, kv_width), layer.k_norm, dim, trig);
        auto v = p.narrow(1, width + kv_width, kv_width).reshape({n, -1, dim});
        if (frames)
            mixed = frames->attention(q, k, v);
        else
            mixed = attend(q, k, v, sliding, *plan) *
                    p.narrow(1, width + kv_width * 2, 16).sigmoid().unsqueeze(-1);
        mixed = mixed.reshape({n, width});
    }
    auto value = project(mixed, layer.out);
    if (layer.post.defined())
        value = norm(value, layer.post);
    return layer.feed_forward(x + value);
}

struct Tower : torch::CustomClassHolder {
    std::vector<Layer> layers;
    Tensor norm_weight;
    Weights top;
    explicit Tower(c10::List<Weights> weights, Tensor norm_weight, Weights top)
        : norm_weight(std::move(norm_weight)), top(std::move(top)) {
        for (auto layer : weights)
            layers.emplace_back(static_cast<Weights>(layer));
    }
    Tensor text(Tensor x, std::vector<Sizes> lengths) {
        TORCH_CHECK(layers.size() == 24 && x.dim() == 2 && x.size(1) == 2048 && x.size(0) <= 8192 &&
                        !lengths.empty() && x.size(0) % lengths.size() == 0 &&
                        x.scalar_type() == at::kBFloat16,
                    "Invalid language model input");
        SetPlan plan(lengths, x);
        auto full = text_rope(x, plan, false), window = text_rope(x, plan, true);
        for (int i = 0; i < layers.size(); ++i) {
            bool sliding = i != 0 && i % 4 == 0;
            x = block(layers[i], x, sliding ? window : full, &plan, sliding, nullptr);
        }
        return norm(x, norm_weight);
    }
    Tensor vision(const Tensor &pixels, const Tensor &positions, Sizes grid) {
        TORCH_CHECK(layers.size() == 14 && pixels.dim() == 2 && pixels.size(1) == 1536 &&
                        positions.size(0) == pixels.size(0),
                    "Invalid d1 vision input");
        Frames frames(grid, pixels.size(0));
        auto x = norm(at::linear(pixels, top.at("vision_tower.patchifier.weight")), norm_weight);
        auto trig = vision_rope(positions);
        for (const auto &layer : layers)
            x = block(layer, x, trig, nullptr, false, &frames);
        auto parameter = [&](const char *name) {
            return top.at(std::string("multi_modal_projector.") + name);
        };
        auto merged =
            at::layer_norm(x, {1024}, parameter("layer_norm.weight"), parameter("layer_norm.bias"), 1e-6);
        auto projected =
            at::linear(merged.reshape({-1, 4096}), parameter("linear_1.weight"), parameter("linear_1.bias"));
        return at::linear(at::gelu(projected), parameter("linear_2.weight"), parameter("linear_2.bias"));
    }
};

} // namespace
TORCH_LIBRARY(light_d1, m) {
    m.def("sliding_attention", &sliding_attention);
    m.def("expand_matrix", &expand_matrix);
    m.class_<Tower>("Tower")
        .def(torch::init<c10::List<Weights>, Tensor, Weights>())
        .def("text", &Tower::text)
        .def("vision", &Tower::vision);
}
