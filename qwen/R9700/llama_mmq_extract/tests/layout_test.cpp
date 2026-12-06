#include "light_llama_mmq.h"
#include <cassert>

int main() {
    assert(light_mmq_q8_1_bytes(128, 1) == 144);
    assert(light_mmq_q8_1_bytes(4096, 512) == 4096u/128u*144u*512u);
    assert(light_mmq_q8_1_bytes(127, 1) == 0);
}
