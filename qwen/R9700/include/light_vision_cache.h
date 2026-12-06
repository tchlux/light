#pragma once
#include "light_vision.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <list>
#include <vector>

// Owned by one loaded projector context and used under the vision gate. Exact
// encoded-byte equality avoids hash collisions; no state survives model reload.
class light_vision_cache {
  struct entry {
    std::vector<uint8_t> image;
    std::vector<float> embedding;
    light_vision_limits limits;
    light_vision_result metadata;
    uint64_t bytes() const { return image.size()+embedding.size()*sizeof(float)+sizeof(entry); }
  };
  std::list<entry> entries_;
  light_vision_cache_stats stats_{};
  static bool same_limits(const light_vision_limits &a,const light_vision_limits &b) {
    return a.max_width==b.max_width && a.max_height==b.max_height &&
      a.max_pixels==b.max_pixels && a.min_visual_tokens==b.min_visual_tokens &&
      a.max_visual_tokens==b.max_visual_tokens && a.threads==b.threads;
  }
public:
  explicit light_vision_cache(uint64_t capacity=256ull*1024*1024) { stats_.capacity_bytes=capacity; }
  const light_vision_cache_stats &stats() const { return stats_; }
  // hit=false is a miss; an allocation error is returned without changing out.
  light_status lookup(const uint8_t *image,size_t bytes,const light_vision_limits &limits,
                      light_vision_result *out,bool &hit) {
    hit=false;
    auto found=std::find_if(entries_.begin(),entries_.end(),[&](const entry &e) {
      return e.image.size()==bytes && same_limits(e.limits,limits) &&
             std::memcmp(e.image.data(),image,bytes)==0;
    });
    if(found==entries_.end()) { ++stats_.misses; return LIGHT_OK; }
    const size_t size=found->embedding.size()*sizeof(float);
    float *copy=static_cast<float*>(std::malloc(size));
    if(!copy) return LIGHT_ERR_NOMEM;
    std::memcpy(copy,found->embedding.data(),size);
    *out=found->metadata;
    out->embeddings=copy;
    out->decode_ns=out->preprocess_ns=out->encode_ns=0;
    out->cache_hit=1;
    ++stats_.hits;
    stats_.avoided_encode_ns+=found->metadata.encode_ns;
    entries_.splice(entries_.begin(),entries_,found);
    hit=true;
    return LIGHT_OK;
  }
  void insert(const uint8_t *image,size_t bytes,const light_vision_limits &limits,
              const light_vision_result &result) noexcept {
    const uint64_t elements=uint64_t(result.visual_tokens)*LIGHT_VISION_EMBEDDING_DIM;
    if(!result.embeddings || !elements || bytes>stats_.capacity_bytes ||
       elements*sizeof(float)+sizeof(entry)>stats_.capacity_bytes-bytes) return;
    try {
      entry e;
      e.image.assign(image,image+bytes);
      e.embedding.assign(result.embeddings,result.embeddings+elements);
      e.limits=limits;e.metadata=result;e.metadata.embeddings=nullptr;
      const uint64_t size=e.bytes();
      // Allocate the list node before eviction, so cache allocation failures
      // leave existing entries usable and never fail an otherwise valid encode.
      entries_.push_front(std::move(e));
      while(stats_.resident_bytes>stats_.capacity_bytes-size) {
        stats_.resident_bytes-=entries_.back().bytes();
        entries_.pop_back();++stats_.evictions;
      }
      stats_.resident_bytes+=size;
    } catch (...) { ++stats_.insert_failures; }
  }
};
