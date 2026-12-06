#include "json.hpp"
#include "light_tokenizer.h"
#include "openai_chat.h"
#include <fstream>
#include <iostream>
#include <sstream>

using json = nlohmann::json;

static std::string read_all(const char *path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open request file");
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

int main(int argc, char **argv) {
  if ((argc != 5 && argc != 7) || std::string(argv[1]) != "-m" ||
      std::string(argv[3]) != "-f" ||
      (argc == 7 && std::string(argv[5]) != "--variant"))
    return 2;
  const std::string variant = argc == 7 ? argv[6] : "pinned";
  light_tokenizer tokenizer{};
  light_tokenizer_init(&tokenizer);
  if (light_tokenizer_load(&tokenizer, argv[2]) != LIGHT_OK) return 3;
  try {
    const char *name = nullptr;
    if (light_tokenizer_metadata(&tokenizer, "general.name", &name) != LIGHT_OK)
      throw std::runtime_error("model name metadata is missing");
    const json body = json::parse(read_all(argv[4]));
    const light_openai::parsed parsed = light_openai::parse(body, {}, name, variant);
    uint32_t count = 0;
    if (light_tokenize_special(&tokenizer, parsed.prompt.c_str(), nullptr, 0,
                               &count, 0) != LIGHT_ERR_NOMEM)
      throw std::runtime_error("prompt tokenization failed");
    std::vector<uint32_t> tokens(count);
    if (light_tokenize_special(&tokenizer, parsed.prompt.c_str(), tokens.data(),
                               count, &count, 0) != LIGHT_OK)
      throw std::runtime_error("prompt tokenization failed");
    std::cout << json{{"model", name},
                      {"template_renderer", parsed.template_renderer},
                      {"template_contract", light_openai::template_contract_revision},
                      {"prompt", parsed.prompt},
                      {"token_count", count}, {"token_ids", tokens},
                      {"reasoning_effort", parsed.reasoning_effort},
                      {"enable_thinking", parsed.enable_thinking}}
                     .dump() << '\n';
  } catch (const light_openai::api_error &error) {
    std::cerr << error.code << ": " << error.what() << '\n';
    light_tokenizer_free(&tokenizer);
    return 4;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    light_tokenizer_free(&tokenizer);
    return 5;
  }
  light_tokenizer_free(&tokenizer);
  return 0;
}
