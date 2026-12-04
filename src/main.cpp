// run_model: load a safetensors checkpoint and generate text (or dump logits for testing).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "generate.hpp"
#include "model.hpp"

namespace {

void usage() {
    std::cerr <<
        R"(usage: run_model <model.safetensors> [options]

generation:
  --prompt TEXT        prompt text (default: "\n")
  --steps N            max new tokens (default: 200)
  --temp F             sampling temperature, 0 = greedy (default: 0.8)
  --top-k K            top-k sampling, 0 = off (default: 40)
  --top-p F            nucleus sampling, 1 = off (default: 1.0)
  --seed N             RNG seed (default: 42)
  --no-kv-cache        recompute the whole sequence every step (baseline)
  --print-ids          print generated token ids instead of text
  --quiet              don't stream text, only print stats

testing:
  --tokens 1,2,3       token ids to run through the model
  --logits-out PATH    write float32 logits [T, vocab] for --tokens and exit
  --incremental        with --logits-out: feed tokens one at a time through the KV cache
)";
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) ids.push_back(std::stoi(item));
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string model_path = argv[1];
    std::string prompt = "\n", tokens_arg, logits_out;
    int steps = 200;
    bool use_cache = true, print_ids = false, quiet = false, incremental = false;
    SamplerConfig scfg;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--prompt") prompt = next();
        else if (a == "--steps") steps = std::stoi(next());
        else if (a == "--temp") scfg.temperature = std::stof(next());
        else if (a == "--top-k") scfg.top_k = std::stoi(next());
        else if (a == "--top-p") scfg.top_p = std::stof(next());
        else if (a == "--seed") scfg.seed = std::stoull(next());
        else if (a == "--no-kv-cache") use_cache = false;
        else if (a == "--print-ids") print_ids = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--tokens") tokens_arg = next();
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--incremental") incremental = true;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { std::cerr << "unknown option " << a << "\n"; usage(); return 1; }
    }

    try {
        Transformer model(model_path);
        const ModelConfig& cfg = model.config();
        KVCache cache(cfg);

        if (!logits_out.empty()) {
            const std::vector<int> ids = parse_ids(tokens_arg);
            std::vector<float> logits;
            if (incremental) {
                for (size_t t = 0; t < ids.size(); ++t) {
                    auto step = model.forward({ids[t]}, static_cast<int>(t), cache);
                    logits.insert(logits.end(), step.begin(), step.end());
                }
            } else {
                logits = model.forward(ids, 0, cache, /*all_logits=*/true);
            }
            std::ofstream out(logits_out, std::ios::binary);
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
            return 0;
        }

        std::vector<int> prompt_ids = tokens_arg.empty() ? ByteTokenizer::encode(prompt) : parse_ids(tokens_arg);
        Sampler sampler(scfg);
        GenerationStats st;
        if (!quiet && !print_ids) std::cout << ByteTokenizer::decode(prompt_ids) << std::flush;

        auto out = generate(model, cache, prompt_ids, steps, sampler, use_cache, &st, [&](int tok) {
            if (!quiet && !print_ids) std::cout << static_cast<char>(tok) << std::flush;
        });
        if (print_ids) {
            for (size_t i = 0; i < out.size(); ++i) std::cout << (i ? "," : "") << out[i];
            std::cout << "\n";
        } else if (!quiet) {
            std::cout << "\n";
        }

        std::fprintf(stderr,
                     "[stats] params=%zu prompt_tokens=%d generated=%d prefill_ms=%.2f decode_ms=%.2f "
                     "decode_tok_per_s=%.1f kv_cache=%s kv_cache_mb=%.2f\n",
                     model.num_parameters(), st.prompt_tokens, st.generated_tokens, st.prefill_ms,
                     st.decode_ms, st.decode_tokens_per_s(), use_cache ? "on" : "off",
                     cache.bytes() / (1024.0 * 1024.0));
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
