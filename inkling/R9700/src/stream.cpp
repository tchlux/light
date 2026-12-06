#include "light_stream.h"
static thread_local void *active_stream = nullptr;
extern "C" void *light_stream_resolve(void *requested) {
  return requested ? requested : active_stream;
}
extern "C" void light_stream_set(void *stream) { active_stream = stream; }
