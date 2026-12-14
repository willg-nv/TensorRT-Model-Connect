/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::nemotron35_transcribe {
namespace {

using Json = nlohmann::json;
using Bytes = std::vector<char>;

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum generated tokens, bounded by remaining decoder capacity."},
};

struct HostTensor {
    Bytes bytes;
    std::vector<std::int64_t> shape;
    DType dtype{DType::kFloat32};

    Tensor view() { return {bytes.data(), shape, dtype}; }
};

HostTensor copy(const Tensor& tensor) {
    if (tensor.data == nullptr || tensor.nbytes() == 0)
        throw std::runtime_error("empty Nemotron engine output");
    const auto* begin = static_cast<const char*>(tensor.data);
    return {{begin, begin + tensor.nbytes()}, tensor.shape, tensor.dtype};
}

template <typename T>
T load(const char* source) {
    T value;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

float from_bf16(std::uint16_t value) {
    const auto bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float from_bf16(const char* data) {
    return from_bf16(load<std::uint16_t>(data));
}

std::uint16_t to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

void store_bf16(char* data, float value) {
    const auto word = to_bf16(value);
    std::memcpy(data, &word, sizeof(word));
}

int positive(const Json& json, std::string_view key, int limit) {
    const auto value = json.at(key).get<int>();
    if (value <= 0 || value > limit)
        throw std::runtime_error("invalid Nemotron dimension " + std::string(key));
    return value;
}

std::vector<float> floats(const Bytes& bytes, std::size_t count) {
    if (bytes.size() != count * sizeof(float))
        throw std::runtime_error("invalid Nemotron float section size");
    std::vector<float> result(count);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

struct AudioGeometry {
    int rate;
    int fft;
    int hop;
    int bins;
    int frames;
    int factor;
    int max_samples;
    float preemphasis;
};

void fft(std::vector<std::complex<double>>& values) {
    constexpr double pi = 3.14159265358979323846;
    for (std::size_t i = 1, j = 0; i < values.size(); ++i) {
        auto bit = values.size() >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j)
            std::swap(values[i], values[j]);
    }
    for (std::size_t span = 2; span <= values.size(); span *= 2) {
        const auto step = std::polar(1.0, -2.0 * pi / static_cast<double>(span));
        const auto half = span / 2;
        for (std::size_t start = 0; start < values.size(); start += span) {
            std::complex<double> rotation = 1.0;
            for (std::size_t j = 0; j < half; ++j) {
                const auto even = values[start + j];
                const auto odd = rotation * values[start + half + j];
                values[start + j] = even + odd;
                values[start + half + j] = even - odd;
                rotation *= step;
            }
        }
    }
}

std::vector<float> log_mel(const AudioGeometry& g, const internal::AudioView& audio,
                           const std::vector<float>& window, const std::vector<float>& mel) {
    const auto channels = audio.channels ? audio.channels : 1;
    if (audio.sample_rate.value_or(g.rate) != static_cast<std::uint32_t>(g.rate) ||
        audio.samples.empty() || audio.samples.size() % channels != 0)
        throw std::invalid_argument("Nemotron expects finite 16 kHz PCM with complete frames");
    const auto sample_count = audio.samples.size() / channels;
    if (sample_count < static_cast<std::size_t>(g.hop) ||
        sample_count > static_cast<std::size_t>(g.max_samples))
        throw std::invalid_argument("Nemotron audio must fit the bundle's 30-second input profile");

    std::vector<float> pcm(sample_count);
    float previous = 0.0F;
    for (std::size_t frame = 0; frame < sample_count; ++frame) {
        double sum = 0.0;
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const auto sample = audio.samples[frame * channels + channel];
            if (!std::isfinite(sample))
                throw std::invalid_argument("PCM samples must be finite");
            sum += sample;
        }
        const auto now = static_cast<float>(sum / static_cast<double>(channels));
        pcm[frame] = now - previous * g.preemphasis;
        previous = now;
    }

    const auto spectral_bins = g.fft / 2 + 1;
    const int valid_frames = static_cast<int>(sample_count / g.hop);
    std::vector<float> output(static_cast<std::size_t>(g.frames) * g.bins, 0.0F);
    std::vector<std::complex<double>> spectrum(g.fft);
    std::vector<float> power(spectral_bins);
    for (int row = 0; row < valid_frames; ++row) {
        for (int sample = 0; sample < g.fft; ++sample) {
            const int index = row * g.hop - g.fft / 2 + sample;
            spectrum[sample] = index >= 0 && index < static_cast<int>(sample_count)
                                   ? pcm[index] * window[sample]
                                   : 0.0;
        }
        fft(spectrum);
        for (int freq = 0; freq < spectral_bins; ++freq)
            power[freq] = static_cast<float>(std::norm(spectrum[freq]));
        for (int bin = 0; bin < g.bins; ++bin) {
            float value = 0.0F;
            for (int freq = 0; freq < spectral_bins; ++freq)
                value += power[freq] * mel[static_cast<std::size_t>(freq) * g.bins + bin];
            output[static_cast<std::size_t>(row) * g.bins + bin] = std::log(value + 0x1p-24F);
        }
    }
    return output;
}

std::vector<std::string> decode_table(const Bytes& bytes, int vocab) {
    std::vector<std::string> result;
    result.reserve(vocab);
    std::size_t offset = 0;
    for (int i = 0; i < vocab; ++i) {
        if (bytes.size() - offset < sizeof(std::uint32_t))
            throw std::runtime_error("truncated Nemotron decode table");
        const auto length = load<std::uint32_t>(bytes.data() + offset);
        offset += sizeof(std::uint32_t);
        if (length > bytes.size() - offset)
            throw std::runtime_error("truncated Nemotron decode entry");
        result.emplace_back(bytes.data() + offset, length);
        offset += length;
    }
    if (offset != bytes.size())
        throw std::runtime_error("extra data in Nemotron decode table");
    return result;
}

struct Layer {
    std::string kind;
    std::unordered_map<std::string, std::string> weights;
};

struct Cache {
    HostTensor first;
    HostTensor second;
};

struct Assignment {
    int row;
    float probability;
};

class Transcriber final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    explicit Transcriber(const FamilyContext& context) : bundle_(context.reader) {
        const auto data = bundle_.read_section("runtime.json");
        const auto config = Json::parse(data.begin(), data.end());
        rows_ = positive(config, "rows", 2048);
        hidden_ = positive(config, "hidden_size", 16384);
        vocab_ = positive(config, "vocab_size", 262144);
        max_tokens_ = positive(config, "tokens", rows_);
        experts_ = positive(config, "experts", 512);
        topk_ = positive(config, "topk", experts_);
        expert_width_ = positive(config, "expert_width", 16384);
        audio_ = {
            positive(config, "sample_rate", 48000),      positive(config, "n_fft", 2048),
            positive(config, "hop_length", 1024),        positive(config, "mel_bins", 512),
            positive(config, "audio_frames", 8192),      positive(config, "subsampling_factor", 32),
            positive(config, "max_samples", 60 * 48000), config.at("preemphasis").get<float>(),
        };
        if ((audio_.fft & (audio_.fft - 1)) != 0 ||
            audio_.max_samples / audio_.hop > audio_.frames || audio_.frames % audio_.factor != 0 ||
            !std::isfinite(audio_.preemphasis))
            throw std::runtime_error("invalid Nemotron audio frontend geometry");
        prefix_ = ids(config, "prefix");
        suffix_ = ids(config, "suffix");
        eos_ = ids(config, "eos");
        if (prefix_.size() + suffix_.size() + audio_.frames / audio_.factor >=
            static_cast<std::size_t>(rows_))
            throw std::runtime_error("bundle prompt exceeds decoder capacity");
        for (const auto& layer : config.at("layers")) {
            const auto kind = layer.at("kind").get<std::string>();
            if (kind != "mamba" && kind != "attention" && kind != "router")
                throw std::runtime_error("invalid Nemotron decoder layer kind");
            layers_.push_back({kind, layer.at("weights").get<decltype(Layer::weights)>()});
        }
        if (layers_.empty() || layers_.size() > 128)
            throw std::runtime_error("invalid Nemotron layer inventory");
        head_ = config.at("head").get<decltype(Layer::weights)>();
        mel_ = floats(bundle_.read_section("mel.bin"),
                      static_cast<std::size_t>(audio_.fft / 2 + 1) * audio_.bins);
        window_ = floats(bundle_.read_section("window.bin"), audio_.fft);
        tokens_ = decode_table(bundle_.read_section("decode.bin"), vocab_);
        ModuleCreateOptions options;
        for (const std::string name : {"audio", "mamba_prefill", "mamba_step", "attention_prefill",
                                       "attention_step", "router", "expert", "head"}) {
            const auto plan = bundle_.read_section(name + ".plan");
            auto module = context.backend.create_module(plan.data(), plan.size(), options);
            if (!module || !module->ok())
                throw std::runtime_error("could not load Nemotron engine " + name);
            if (options.stream == nullptr)
                options.stream = module->stream();
            modules_.emplace(name, std::move(module));
        }
    }

    const char* task() const noexcept override {
        return internal::ISpeechTranscription::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ISpeechTranscription>(*this, kFields)};
    }

    TextResult run(const internal::SpeechTranscriptionRequest& request,
                   internal::ConfigView config) override {
        std::scoped_lock lock(mutex_);
        auto features = log_mel(audio_, request.audio, window_, mel_);
        const auto samples =
            request.audio.samples.size() / (request.audio.channels ? request.audio.channels : 1);
        const int valid = static_cast<int>(samples / audio_.hop);
        const int audio_rows = (valid + audio_.factor - 1) / audio_.factor;
        const int prompt_rows = static_cast<int>(prefix_.size() + suffix_.size()) + audio_rows;
        const auto room = rows_ - prompt_rows;
        const auto requested =
            internal::config_get<std::int64_t>(config, kFields, "max_new_tokens");
        if (requested && (*requested <= 0 || *requested > room))
            throw internal::ConfigError(
                "max_new_tokens exceeds Nemotron's available decoder capacity");
        const auto limit = requested.value_or(std::min(max_tokens_, room));

        std::vector<std::int32_t> mask(audio_.frames, 1);
        std::fill_n(mask.begin(), valid, 0);
        auto encoded = modules_.at("audio")->forward({
            {"features", {features.data(), {1, audio_.frames, audio_.bins}, DType::kFloat32}},
            {"attention_mask", {mask.data(), {1, audio_.frames}, DType::kInt32}},
        });
        const auto& embedding = encoded.at("audio_embedding");
        if (embedding.dtype != DType::kBFloat16 || embedding.data == nullptr ||
            embedding.numel() < static_cast<std::size_t>(audio_rows) * hidden_)
            throw std::runtime_error("invalid Nemotron acoustic projection");

        HostTensor hidden{Bytes(static_cast<std::size_t>(prompt_rows) * row_bytes()),
                          {prompt_rows, hidden_},
                          DType::kBFloat16};
        auto* cursor = hidden.bytes.data();
        for (const auto token : prefix_) {
            embed(token, cursor);
            cursor += row_bytes();
        }
        std::memcpy(cursor, embedding.data, static_cast<std::size_t>(audio_rows) * row_bytes());
        cursor += static_cast<std::size_t>(audio_rows) * row_bytes();
        for (const auto token : suffix_) {
            embed(token, cursor);
            cursor += row_bytes();
        }

        std::vector<Cache> cache(layers_.size());
        TextResult result;
        for (int index = 0; index < limit; ++index) {
            const auto token = decode(std::move(hidden), cache, index != 0);
            if (std::find(eos_.begin(), eos_.end(), token) != eos_.end())
                break;
            result.token_ids.push_back(token);
            result.text += tokens_.at(token);
            if (index + 1 < limit) {
                hidden = {Bytes(row_bytes()), {1, hidden_}, DType::kBFloat16};
                embed(token, hidden.bytes.data());
            }
        }
        return result;
    }

  private:
    std::vector<std::int32_t> ids(const Json& config, std::string_view field) const {
        const auto values = config.at(field).get<std::vector<std::int32_t>>();
        if (values.empty() || std::any_of(values.begin(), values.end(),
                                          [&](auto token) { return token < 0 || token >= vocab_; }))
            throw std::runtime_error("invalid Nemotron token section " + std::string(field));
        return values;
    }

    std::size_t row_bytes() const {
        return static_cast<std::size_t>(hidden_) * sizeof(std::uint16_t);
    }

    void embed(int token, char* target) {
        // The vocabulary is shared by both the prompt and every decode step.
        const auto& section = head_.at("embedding");
        auto [it, absent] = weights_.try_emplace(section);
        if (absent)
            it->second = bundle_.read_section(section);
        const auto offset = static_cast<std::size_t>(token) * row_bytes();
        if (offset + row_bytes() > it->second.size())
            throw std::runtime_error("Nemotron token embedding exceeds its section");
        std::memcpy(target, it->second.data() + offset, row_bytes());
    }

    void add_weights(ITrtModule& module, const std::unordered_map<std::string, std::string>& names,
                     TensorMap& input) {
        for (const auto& info : module.input_info()) {
            const auto name = names.find(info.name);
            if (name == names.end())
                continue;
            auto [it, absent] = weights_.try_emplace(name->second);
            if (absent)
                it->second = bundle_.read_section(name->second);
            Tensor tensor{it->second.data(), info.shape, info.dtype};
            if (tensor.nbytes() != it->second.size())
                throw std::runtime_error("Nemotron weight size differs from engine: " +
                                         name->second);
            input.emplace(info.name, std::move(tensor));
        }
    }

    HostTensor moe(const Layer& layer, HostTensor& hidden) {
        auto& router = *modules_.at("router");
        auto& expert = *modules_.at("expert");
        TensorMap input{{"hidden", hidden.view()}};
        add_weights(router, layer.weights, input);
        const auto routed = router.forward(input);
        const auto& ids = routed.at("expert_ids");
        const auto& probabilities = routed.at("probabilities");
        const auto& normalized = routed.at("normalized");
        const auto& shared = routed.at("shared_output");
        const auto count = static_cast<int>(hidden.shape.at(0));
        if (ids.numel() != static_cast<std::size_t>(count) * topk_ ||
            probabilities.numel() != ids.numel() || normalized.nbytes() != hidden.bytes.size() ||
            shared.nbytes() != hidden.bytes.size() || ids.dtype != DType::kInt32 ||
            probabilities.dtype != DType::kFloat32 || normalized.dtype != DType::kBFloat16 ||
            shared.dtype != DType::kBFloat16)
            throw std::runtime_error("invalid Nemotron router outputs");

        std::vector<std::vector<Assignment>> dispatch(experts_);
        const auto* id_bytes = static_cast<const char*>(ids.data);
        const auto* prob_bytes = static_cast<const char*>(probabilities.data);
        for (int row = 0; row < count; ++row) {
            for (int rank = 0; rank < topk_; ++rank) {
                const auto offset = static_cast<std::size_t>(row) * topk_ + rank;
                const auto id = load<std::int32_t>(id_bytes + offset * sizeof(std::int32_t));
                const auto probability = load<float>(prob_bytes + offset * sizeof(float));
                if (id < 0 || id >= experts_ || !std::isfinite(probability))
                    throw std::runtime_error("invalid Nemotron expert assignment");
                dispatch[id].push_back({row, probability});
            }
        }

        const auto bytes = row_bytes();
        const auto matrix = bytes * expert_width_;
        const auto* normalized_rows = static_cast<const char*>(normalized.data);
        std::vector<float> sum(static_cast<std::size_t>(count) * hidden_);
        const auto& up_name = layer.weights.at("up");
        const auto& down_name = layer.weights.at("down");
        for (int id = 0; id < experts_; ++id) {
            const auto& rows = dispatch[id];
            if (rows.empty())
                continue;
            Bytes activation(rows.size() * bytes);
            for (std::size_t i = 0; i < rows.size(); ++i)
                std::memcpy(activation.data() + i * bytes, normalized_rows + rows[i].row * bytes,
                            bytes);
            auto up = bundle_.read_section_range(up_name, id * matrix, matrix);
            auto down = bundle_.read_section_range(down_name, id * matrix, matrix);
            const auto result = expert.forward({
                {"hidden",
                 {activation.data(),
                  {static_cast<std::int64_t>(rows.size()), hidden_},
                  DType::kBFloat16}},
                {"up", {up.data(), {hidden_, expert_width_}, DType::kBFloat16}},
                {"down", {down.data(), {expert_width_, hidden_}, DType::kBFloat16}},
            });
            const auto& output = result.at("expert_output");
            if (output.dtype != DType::kBFloat16 || output.nbytes() != activation.size())
                throw std::runtime_error("invalid Nemotron expert output");
            const auto* values = static_cast<const char*>(output.data);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                auto* target = sum.data() + static_cast<std::size_t>(rows[i].row) * hidden_;
                const auto* value = values + i * bytes;
                for (int col = 0; col < hidden_; ++col)
                    target[col] += rows[i].probability * from_bf16(value + col * 2);
            }
        }

        const auto* shared_values = static_cast<const char*>(shared.data);
        for (std::size_t index = 0; index < sum.size(); ++index) {
            auto* residual = hidden.bytes.data() + index * 2;
            const auto first = from_bf16(to_bf16(sum[index]));
            const auto rounded = to_bf16(first + from_bf16(shared_values + index * 2));
            const auto combined = from_bf16(rounded);
            store_bf16(residual, from_bf16(residual) + combined);
        }
        return std::move(hidden);
    }

    int decode(HostTensor hidden, std::vector<Cache>& cache, bool step) {
        for (std::size_t position = 0; position < layers_.size(); ++position) {
            const auto& layer = layers_[position];
            if (layer.kind == "router") {
                hidden = moe(layer, hidden);
                continue;
            }
            auto& module = *modules_.at(layer.kind + (step ? "_step" : "_prefill"));
            auto& row = cache[position];
            const bool mamba = layer.kind == "mamba";
            TensorMap input{{"hidden", hidden.view()}};
            if (step) {
                input.emplace(mamba ? "past_conv" : "past_k", row.first.view());
                input.emplace(mamba ? "past_state" : "past_v", row.second.view());
            }
            add_weights(module, layer.weights, input);
            const auto output = module.forward(input);
            hidden = copy(output.at("next_hidden"));
            row.first = copy(output.at(mamba ? "next_conv" : "next_k"));
            row.second = copy(output.at(mamba ? "next_state" : "next_v"));
        }
        auto& head = *modules_.at("head");
        auto* last = hidden.bytes.data() + hidden.bytes.size() - row_bytes();
        TensorMap input{{"hidden", {last, {1, hidden_}, DType::kBFloat16}}};
        add_weights(head, head_, input);
        const auto result = head.forward(input);
        const auto& logits = result.at("logits");
        if (logits.dtype != DType::kFloat32 || logits.numel() != static_cast<std::size_t>(vocab_))
            throw std::runtime_error("invalid Nemotron decoder logits");
        const auto* values = static_cast<const char*>(logits.data);
        float maximum = -std::numeric_limits<float>::infinity();
        int token = -1;
        for (int index = 0; index < vocab_; ++index) {
            const auto score = load<float>(values + index * sizeof(float));
            if (score > maximum) {
                token = index;
                maximum = score;
            }
        }
        if (token < 0 || !std::isfinite(maximum))
            throw std::runtime_error("Nemotron decoder produced nonfinite logits");
        return token;
    }

    BundleReader bundle_;
    int rows_, hidden_, vocab_, max_tokens_, experts_, topk_, expert_width_;
    AudioGeometry audio_;
    std::vector<Layer> layers_;
    std::unordered_map<std::string, std::string> head_;
    std::unordered_map<std::string, Bytes> weights_;
    std::unordered_map<std::string, std::unique_ptr<ITrtModule>> modules_;
    std::vector<float> mel_, window_;
    std::vector<std::int32_t> prefix_, suffix_, eos_;
    std::vector<std::string> tokens_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::nemotron35_transcribe

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("nemotron35_transcribe does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ISpeechTranscription::kTask)
        throw std::invalid_argument("unsupported Nemotron 3.5 Transcribe task");
    return new trtmc::nemotron35_transcribe::Transcriber(context);
}
