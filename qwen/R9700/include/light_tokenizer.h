#ifndef LIGHT_TOKENIZER_H
#define LIGHT_TOKENIZER_H
#include "light.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct light_tokenizer {
  void *internal;
  uint32_t vocabulary_size;
  uint32_t bos_token;
  uint32_t eos_token;
  uint32_t padding_token;
} light_tokenizer;
void light_tokenizer_init(light_tokenizer *tokenizer);
void light_tokenizer_free(light_tokenizer *tokenizer);
light_status light_tokenizer_load(light_tokenizer *tokenizer, const char *gguf_path);
light_status light_tokenize(const light_tokenizer *tokenizer, const char *text,
                            uint32_t *tokens, uint32_t capacity,
                            uint32_t *token_count, int add_bos);
light_status light_tokenize_special(const light_tokenizer *tokenizer,
                                    const char *text, uint32_t *tokens,
                                    uint32_t capacity, uint32_t *token_count,
                                    int add_bos);
light_status light_token_piece(const light_tokenizer *tokenizer, uint32_t token,
                               char *text, uint32_t capacity,
                               uint32_t *text_bytes);
light_status light_token_lookup(const light_tokenizer *tokenizer,
                                const char *piece, uint32_t *token);
light_status light_tokenizer_metadata(const light_tokenizer *tokenizer,
                                      const char *key, const char **value);
#ifdef __cplusplus
}
#endif
#endif
