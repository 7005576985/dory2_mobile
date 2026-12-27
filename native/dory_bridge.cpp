#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define DORY_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "DoryBridge", __VA_ARGS__)
#define DORY_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "DoryBridge", __VA_ARGS__)
#else
#define DORY_LOGI(...) std::fprintf(stderr, __VA_ARGS__)
#define DORY_LOGE(...) std::fprintf(stderr, __VA_ARGS__)
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DORY_API __attribute__((visibility("default")))
#else
#define DORY_API
#endif

namespace {

std::mutex g_engine_mutex;
llama_model* g_model = nullptr;
llama_context* g_ctx = nullptr;
llama_sampler* g_sampler = nullptr;
std::atomic<bool> g_stop_requested{false};
bool g_backend_initialized = false;

void free_locked() {
    if (g_sampler != nullptr) {
        llama_sampler_free(g_sampler);
        g_sampler = nullptr;
    }
    if (g_ctx != nullptr) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}

size_t utf8_complete_prefix_len(const std::string& buf) {
    const size_t n = buf.size();
    if (n == 0) {
        return 0;
    }
    // Walk back at most 3 bytes to see if the trailing sequence is an incomplete UTF-8 char
    size_t i = n;
    while (i > 0 && i > n - 4) {
        --i;
        const unsigned char c = static_cast<unsigned char>(buf[i]);
        if ((c & 0x80) == 0x00) {
            return n; // ASCII byte at the end -> entire buffer is complete
        }
        if ((c & 0xC0) == 0xC0) {
            size_t expected = 0;
            if ((c & 0xE0) == 0xC0) expected = 2;
            else if ((c & 0xF0) == 0xE0) expected = 3;
            else if ((c & 0xF8) == 0xF0) expected = 4;
            else return n; // Invalid lead byte, flush as-is

            if (n - i >= expected) {
                return n; // Complete multi-byte sequence
            }
            return i; // Incomplete trailing sequence; hold back [i..n)
        }
    }
    return n;
}

std::string apply_dory_chat_template(llama_model* model, const char* user_prompt) {
    const char* tmpl = llama_model_chat_template(model, nullptr);
    std::vector<llama_chat_message> messages;
    messages.push_back({"user", user_prompt});

    std::vector<char> formatted(std::strlen(user_prompt) * 2 + 1024);
    int32_t res = llama_chat_apply_template(
        tmpl,
        messages.data(),
        messages.size(),
        true,
        formatted.data(),
        static_cast<int32_t>(formatted.size())
    );

    if (res > static_cast<int32_t>(formatted.size())) {
        formatted.resize(static_cast<size_t>(res) + 1);
        res = llama_chat_apply_template(
            tmpl,
            messages.data(),
            messages.size(),
            true,
            formatted.data(),
            static_cast<int32_t>(formatted.size())
        );
    }

    if (res >= 0) {
        return std::string(formatted.data(), static_cast<size_t>(res));
    }

    // Fallback for custom Jinja templates not recognized by llama_chat_apply_template
    DORY_LOGI("Chat template fallback used for Dory 2.0 reasoning format");
    std::string fallback;
    fallback.reserve(std::strlen(user_prompt) + 128);
    fallback += "<|im_start|>user\n";
    fallback += user_prompt;
    fallback += "<|im_end|>\n<|im_start|>assistant\n<think>\n";
    return fallback;
}

} // namespace

extern "C" {

DORY_API int dory_init(const char* model_path, int num_loops, int n_threads, int n_ctx) {
    if (model_path == nullptr || model_path[0] == '\0') {
        DORY_LOGE("dory_init: invalid model_path");
        return -1;
    }

    g_stop_requested.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    free_locked();

    if (!g_backend_initialized) {
        llama_backend_init();
        g_backend_initialized = true;
    }

    const int clamped_loops = (num_loops <= 0) ? 2 : std::clamp(num_loops, 1, 4);
    const int threads = (n_threads <= 0) ? 2 : n_threads;
    const int ctx_len = (n_ctx <= 0) ? 4096 : n_ctx;

    // Configure Dory 2.0 KV overrides before loading the GGUF model
    llama_model_kv_override kv_overrides[3];
    std::memset(kv_overrides, 0, sizeof(kv_overrides));

    kv_overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::snprintf(kv_overrides[0].key, sizeof(kv_overrides[0].key), "%s", "dory2.num_loops");
    kv_overrides[0].val_i64 = static_cast<int64_t>(clamped_loops);

    kv_overrides[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::snprintf(kv_overrides[1].key, sizeof(kv_overrides[1].key), "%s", "dory2.recurrent_kv_cache_mode");
    std::snprintf(kv_overrides[1].val_str, sizeof(kv_overrides[1].val_str), "%s", "last_loop");

    // Sentinel entry with empty key
    kv_overrides[2].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    kv_overrides[2].key[0] = '\0';

    llama_model_params model_params = llama_model_default_params();
    model_params.load_mode = LLAMA_LOAD_MODE_NONE; // Equivalent to use_mmap = false; prevents flash storage thrashing during looped passes
    model_params.n_gpu_layers = 0; // CPU-only execution on Dimensity 7025-Ultra
    model_params.kv_overrides = kv_overrides;

    DORY_LOGI("Loading Dory 2.0 model: %s (loops=%d, threads=%d, ctx=%d)",
              model_path, clamped_loops, threads, ctx_len);

    g_model = llama_model_load_from_file(model_path, model_params);
    if (g_model == nullptr) {
        DORY_LOGE("dory_init: failed to load model from %s", model_path);
        return -2;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(ctx_len);
    ctx_params.n_batch = 256;
    ctx_params.n_ubatch = 256;
    ctx_params.n_threads = threads;
    ctx_params.n_threads_batch = threads;

    g_ctx = llama_init_from_model(g_model, ctx_params);
    if (g_ctx == nullptr) {
        DORY_LOGE("dory_init: failed to initialize llama_context");
        free_locked();
        return -3;
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    g_sampler = llama_sampler_chain_init(sparams);
    if (g_sampler == nullptr) {
        DORY_LOGE("dory_init: failed to initialize sampler chain");
        free_locked();
        return -4;
    }

    // NVIDIA recommended Dory 2.0 sampling parameters
    llama_sampler_chain_add(g_sampler, llama_sampler_init_temp(1.0f));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    g_stop_requested.store(false, std::memory_order_release);
    DORY_LOGI("Dory 2.0 initialized successfully");
    return 0;
}

DORY_API void dory_generate_stream(
    const char* formatted_prompt,
    void (*token_callback)(const char* token, bool is_done)
) {
    if (token_callback == nullptr) {
        return;
    }
    if (formatted_prompt == nullptr) {
        token_callback("", true);
        return;
    }

    std::lock_guard<std::mutex> lock(g_engine_mutex);
    if (g_model == nullptr || g_ctx == nullptr || g_sampler == nullptr) {
        DORY_LOGE("dory_generate_stream: model not initialized");
        token_callback("", true);
        return;
    }

    g_stop_requested.store(false, std::memory_order_release);
    llama_memory_clear(llama_get_memory(g_ctx), true);
    llama_sampler_reset(g_sampler);

    const std::string prompt = apply_dory_chat_template(g_model, formatted_prompt);
    const llama_vocab* vocab = llama_model_get_vocab(g_model);

    const int32_t max_prompt_tokens = static_cast<int32_t>(prompt.size()) + 64;
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(max_prompt_tokens));
    int32_t n_prompt = llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        prompt_tokens.data(),
        max_prompt_tokens,
        true,
        true
    );

    if (n_prompt < 0) {
        prompt_tokens.resize(static_cast<size_t>(-n_prompt));
        n_prompt = llama_tokenize(
            vocab,
            prompt.c_str(),
            static_cast<int32_t>(prompt.size()),
            prompt_tokens.data(),
            static_cast<int32_t>(prompt_tokens.size()),
            true,
            true
        );
    }

    if (n_prompt <= 0) {
        DORY_LOGE("dory_generate_stream: tokenization failed");
        token_callback("", true);
        return;
    }
    prompt_tokens.resize(static_cast<size_t>(n_prompt));

    const uint32_t n_ctx = llama_n_ctx(g_ctx);
    if (static_cast<uint32_t>(n_prompt) >= n_ctx) {
        DORY_LOGE("dory_generate_stream: prompt (%d tokens) exceeds n_ctx (%u)", n_prompt, n_ctx);
        token_callback("", true);
        return;
    }

    // Decode prompt in 256-token chunks
    constexpr int32_t kChunkSize = 256;
    for (int32_t offset = 0; offset < n_prompt; offset += kChunkSize) {
        if (g_stop_requested.load(std::memory_order_acquire)) {
            token_callback("", true);
            return;
        }
        const int32_t chunk_len = std::min(kChunkSize, n_prompt - offset);
        llama_batch batch = llama_batch_get_one(prompt_tokens.data() + offset, chunk_len);
        if (llama_decode(g_ctx, batch) != 0) {
            DORY_LOGE("dory_generate_stream: llama_decode failed on prompt chunk");
            token_callback("", true);
            return;
        }
    }

    // If fallback template injected <think>\n, emit it so UI opens the reasoning card
    if (prompt.size() >= 8 &&
        prompt.compare(prompt.size() - 8, 8, "<think>\n") == 0) {
        token_callback("<think>\n", false);
    }

    std::string utf8_buffer;
    char piece_buf[256];
    int32_t n_past = n_prompt;

    while (n_past < static_cast<int32_t>(n_ctx)) {
        if (g_stop_requested.load(std::memory_order_acquire)) {
            break;
        }

        const llama_token next_token = llama_sampler_sample(g_sampler, g_ctx, -1);
        llama_sampler_accept(g_sampler, next_token);

        if (llama_vocab_is_eog(vocab, next_token)) {
            break;
        }

        int32_t piece_len = llama_token_to_piece(
            vocab,
            next_token,
            piece_buf,
            sizeof(piece_buf),
            0,
            true
        );

        if (piece_len < 0) {
            std::vector<char> large_buf(static_cast<size_t>(-piece_len));
            piece_len = llama_token_to_piece(
                vocab,
                next_token,
                large_buf.data(),
                static_cast<int32_t>(large_buf.size()),
                0,
                true
            );
            if (piece_len > 0) {
                utf8_buffer.append(large_buf.data(), static_cast<size_t>(piece_len));
            }
        } else if (piece_len > 0) {
            utf8_buffer.append(piece_buf, static_cast<size_t>(piece_len));
        }

        const size_t valid_len = utf8_complete_prefix_len(utf8_buffer);
        if (valid_len > 0) {
            std::string emit = utf8_buffer.substr(0, valid_len);
            utf8_buffer.erase(0, valid_len);
            token_callback(emit.c_str(), false);
        }

        llama_token token_arr[1] = {next_token};
        llama_batch next_batch = llama_batch_get_one(token_arr, 1);
        if (llama_decode(g_ctx, next_batch) != 0) {
            DORY_LOGE("dory_generate_stream: llama_decode failed during generation");
            break;
        }
        ++n_past;
    }

    if (!utf8_buffer.empty()) {
        token_callback(utf8_buffer.c_str(), false);
    }
    token_callback("", true);
}

DORY_API void dory_stop() {
    g_stop_requested.store(true, std::memory_order_release);
}

DORY_API void dory_free() {
    g_stop_requested.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    free_locked();
    DORY_LOGI("Dory 2.0 resources freed");
}

DORY_API int64_t dory_get_rss_bytes() {
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) {
        return -1;
    }
    long size_pages = 0;
    long resident_pages = 0;
    const int matched = std::fscanf(f, "%ld %ld", &size_pages, &resident_pages);
    std::fclose(f);
    if (matched != 2) {
        return -1;
    }
    return static_cast<int64_t>(resident_pages) * 4096LL;
}

} // extern "C"
