#include "light_tokenizer.h"
#include <cstdio>

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  light_tokenizer tokenizer{};
  light_tokenizer_init(&tokenizer);
  light_status status = light_tokenizer_load(&tokenizer, argv[1]);
  if (status != LIGHT_OK) return 3;
  const char *keys[] = {"general.name", "general.architecture",
                        "tokenizer.chat_template"};
  for (const char *key : keys) {
    const char *value = nullptr;
    if (light_tokenizer_metadata(&tokenizer, key, &value) == LIGHT_OK)
      std::printf("%s=%s\n", key, value);
  }
  light_tokenizer_free(&tokenizer);
  return 0;
}
