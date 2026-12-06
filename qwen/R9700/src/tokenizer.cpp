#include "light_tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
struct reader {
  FILE *file;
  bool take(void *p, size_t n) { return std::fread(p, 1, n, file) == n; }
  bool u32(uint32_t &v) { return take(&v, 4); }
  bool u64(uint64_t &v) { return take(&v, 8); }
  bool str(std::string &s) {
    uint64_t n;
    if (!u64(n) || n > (1ull << 30)) return false;
    s.resize((size_t)n);
    return take(s.data(), (size_t)n);
  }
  bool skip(uint64_t n) {
#if defined(_WIN32)
    return n <= INT64_MAX && _fseeki64(file, (int64_t)n, SEEK_CUR) == 0;
#else
    return n <= LONG_MAX && fseek(file, (long)n, SEEK_CUR) == 0;
#endif
  }
};
struct impl {
  std::vector<std::string> vocab;
  std::vector<std::pair<std::string, uint32_t>> specials;
  std::unordered_map<std::string, uint32_t> ids;
  std::unordered_map<std::string, uint32_t> ranks;
  std::unordered_map<std::string, std::string> metadata;
};
size_t scalar_bytes(uint32_t t) {
  static const size_t n[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
  return t < 13 ? n[t] : 0;
}
bool skip_value(reader &r, uint32_t t) {
  if (t == 8) { std::string s; return r.str(s); }
  if (t == 9) {
    uint32_t et; uint64_t n;
    if (!r.u32(et) || !r.u64(n) || n > 10000000) return false;
    if (et != 8) { size_t z=scalar_bytes(et); return z && n <= UINT64_MAX/z && r.skip(n*z); }
    std::string s; for(uint64_t i=0;i<n;i++) if(!r.str(s)) return false; return true;
  }
  size_t n=scalar_bytes(t); return n && r.skip(n);
}
bool read_string_array(reader &r, std::vector<std::string> &out) {
  uint32_t type; uint64_t count;
  if (!r.u32(type) || type != 8 || !r.u64(count) || count > 1000000) return false;
  out.resize((size_t)count);
  for (std::string &s : out) if (!r.str(s)) return false;
  return true;
}
bool read_i32_array(reader &r, std::vector<uint32_t> &out) {
  uint32_t type; uint64_t count;
  if (!r.u32(type) || (type != 4u && type != 5u) || !r.u64(count) ||
      count > 1000000u)
    return false;
  out.resize((size_t)count);
  for (uint32_t &value : out)
    if (!r.u32(value)) return false;
  return true;
}
void append_utf8(std::string &s, uint32_t cp) {
  if(cp<0x80)s.push_back((char)cp);
  else if(cp<0x800){s.push_back((char)(0xc0|(cp>>6)));s.push_back((char)(0x80|(cp&63)));}
  else{s.push_back((char)(0xe0|(cp>>12)));s.push_back((char)(0x80|((cp>>6)&63)));s.push_back((char)(0x80|(cp&63)));}
}
std::string byte_symbol(unsigned char b) {
  uint32_t cp=b;
  if (!((b>=33&&b<=126)||(b>=161&&b<=172)||(b>=174))) {
    uint32_t n=0;
    for(uint32_t x=0;x<b;x++) if(!((x>=33&&x<=126)||(x>=161&&x<=172)||(x>=174))) n++;
    cp=256+n;
  }
  std::string s; append_utf8(s,cp); return s;
}
bool ascii_letter(unsigned char c){return (c>='A'&&c<='Z')||(c>='a'&&c<='z');}
bool ascii_letter_or_utf8(unsigned char c){return ascii_letter(c)||c>=128;}
bool ascii_digit(unsigned char c){return c>='0'&&c<='9';}
bool ascii_space(unsigned char c){return c==' '||c=='\t'||c=='\r'||c=='\n'||c=='\f'||c=='\v';}
bool ascii_newline(unsigned char c){return c=='\r'||c=='\n';}
bool ascii_punctuation(unsigned char c){return !ascii_space(c)&&!ascii_letter_or_utf8(c)&&!ascii_digit(c);}

// Qwen3.5 pre-tokenization rule:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// This ASCII implementation keeps the same boundaries for the server's
// protocol text. In particular, punctuation and its following newline stay
// in one BPE word (for example ">\n").
std::vector<std::string> split_ascii(const std::string &s) {
  std::vector<std::string> out; size_t i=0;
  auto push = [&](size_t begin, size_t end) {
    if (end > begin) out.push_back(s.substr(begin, end - begin));
  };
  while (i < s.size()) {
    const size_t begin = i;
    if (s[i] == '\'' && i + 1 < s.size()) {
      static const char *suffix[]={"s","t","m","d","re","ve","ll"};
      for (const char *q : suffix) {
        const size_t n = std::strlen(q);
        if (i + 1 + n <= s.size() &&
            _strnicmp(s.data() + i + 1, q, n) == 0) {
          i += 1 + n; push(begin, i); goto next_piece;
        }
      }
    }

    // Optional non-letter/non-number prefix followed by a letter run.
    if (!ascii_newline((unsigned char)s[i]) &&
        (ascii_letter_or_utf8((unsigned char)s[i]) ||
         (i + 1 < s.size() && ascii_letter_or_utf8((unsigned char)s[i + 1])))) {
      if (!ascii_letter_or_utf8((unsigned char)s[i])) ++i;
      while (i < s.size() && ascii_letter_or_utf8((unsigned char)s[i])) ++i;
      push(begin, i); goto next_piece;
    }

    // Qwen3.5 emits one tokenization word per digit.
    if (ascii_digit((unsigned char)s[i])) {
      ++i; push(begin, i); goto next_piece;
    }

    // Optional leading space plus punctuation, followed by CR/LF characters.
    {
      size_t pos = i;
      if (s[pos] == ' ' && pos + 1 < s.size() &&
          ascii_punctuation((unsigned char)s[pos + 1])) ++pos;
      if (pos < s.size() && ascii_punctuation((unsigned char)s[pos])) {
        while (pos < s.size() && ascii_punctuation((unsigned char)s[pos])) ++pos;
        while (pos < s.size() && ascii_newline((unsigned char)s[pos])) ++pos;
        i = pos; push(begin, i); goto next_piece;
      }
    }

    // Whitespace rules: newline runs include preceding whitespace; trailing
    // spaces before a following token stay with the whitespace word.
    if (ascii_space((unsigned char)s[i])) {
      size_t pos = i, last_newline = i, count = 0;
      while (pos < s.size() && ascii_space((unsigned char)s[pos])) {
        ++pos; ++count;
        if (ascii_newline((unsigned char)s[pos - 1])) last_newline = pos;
      }
      if (last_newline != i) i = last_newline;
      else if (count > 1 && pos < s.size()) i = pos - 1;
      else i = pos;
      push(begin, i); goto next_piece;
    }

    ++i; push(begin, i);
next_piece:;
  }
  return out;
}
std::vector<std::string> bpe(const impl &x,const std::string &piece) {
  std::vector<std::string> symbols; symbols.reserve(piece.size());
  for(unsigned char c:piece) symbols.push_back(byte_symbol(c));
  while(symbols.size()>1) {
    uint32_t best=UINT32_MAX; size_t at=0;
    for(size_t i=0;i+1<symbols.size();i++) {auto f=x.ranks.find(symbols[i]+" "+symbols[i+1]);if(f!=x.ranks.end()&&f->second<best){best=f->second;at=i;}}
    if(best==UINT32_MAX)break;
    symbols[at]+=symbols[at+1]; symbols.erase(symbols.begin()+at+1);
  }
  return symbols;
}
bool next_utf8(const std::string &s, size_t &at, uint32_t &cp) {
  if (at >= s.size()) return false;
  const uint8_t a = (uint8_t)s[at++];
  if (a < 0x80u) { cp = a; return true; }
  uint32_t n = a < 0xe0u ? 1u : a < 0xf0u ? 2u : 3u;
  cp = a & (0x7fu >> n);
  if (at + n > s.size()) return false;
  while (n--) {
    const uint8_t b = (uint8_t)s[at++];
    if ((b & 0xc0u) != 0x80u) return false;
    cp = (cp << 6) | (b & 0x3fu);
  }
  return true;
}
bool byte_from_alphabet(uint32_t cp, uint8_t &out) {
  if ((cp >= 33u && cp <= 126u) || (cp >= 161u && cp <= 172u) ||
      (cp >= 174u && cp <= 255u)) { out = (uint8_t)cp; return true; }
  uint32_t mapped = 256u;
  for (uint32_t b = 0; b < 256u; ++b) {
    if ((b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) ||
        (b >= 174u && b <= 255u)) continue;
    if (mapped++ == cp) { out = (uint8_t)b; return true; }
  }
  return false;
}
bool decode_piece(const std::string &piece, std::string &out) {
  if (piece.size() >= 4u && piece[0] == '<' && piece[1] == '|') {
    out = piece; return true;
  }
  out.clear(); size_t at = 0;
  while (at < piece.size()) {
    uint32_t cp; uint8_t byte;
    if (!next_utf8(piece, at, cp) || !byte_from_alphabet(cp, byte)) return false;
    out.push_back((char)byte);
  }
  return true;
}
}

extern "C" void light_tokenizer_init(light_tokenizer *t){if(t)std::memset(t,0,sizeof(*t));}
extern "C" void light_tokenizer_free(light_tokenizer *t){if(t){delete static_cast<impl*>(t->internal);light_tokenizer_init(t);}}
extern "C" light_status light_tokenizer_load(light_tokenizer *t,const char *path){
  if(!t||!path||t->internal)return LIGHT_ERR_ARGUMENT; FILE *f=nullptr;
#if defined(_WIN32)
  if(fopen_s(&f,path,"rb")||!f)return LIGHT_ERR_IO;
#else
  f=std::fopen(path,"rb");if(!f)return LIGHT_ERR_IO;
#endif
  reader r{f};uint32_t magic,version;uint64_t tensors,fields;
  if(!r.u32(magic)||!r.u32(version)||!r.u64(tensors)||!r.u64(fields)||magic!=0x46554747u||version!=3){std::fclose(f);return LIGHT_ERR_FORMAT;}
  impl *x=new(std::nothrow)impl;if(!x){std::fclose(f);return LIGHT_ERR_NOMEM;}std::vector<std::string> merges;std::vector<uint32_t> token_types;
  bool model=false,pre=false;uint32_t bos=UINT32_MAX,eos=UINT32_MAX,pad=UINT32_MAX;
  for(uint64_t i=0;i<fields;i++){std::string key;if(!r.str(key)){delete x;std::fclose(f);return LIGHT_ERR_FORMAT;}uint32_t kind;if(!r.u32(kind)){delete x;std::fclose(f);return LIGHT_ERR_FORMAT;}
    if(key=="tokenizer.ggml.tokens"&&kind==9){if(!read_string_array(r,x->vocab)){delete x;std::fclose(f);return LIGHT_ERR_FORMAT;}}
    else if(key=="tokenizer.ggml.merges"&&kind==9){if(!read_string_array(r,merges)){delete x;std::fclose(f);return LIGHT_ERR_FORMAT;}}
    else if(key=="tokenizer.ggml.token_type"&&kind==9){if(!read_i32_array(r,token_types)){delete x;std::fclose(f);return LIGHT_ERR_FORMAT;}}
    else if((key=="tokenizer.ggml.model"||key=="tokenizer.ggml.pre"||key=="tokenizer.chat_template"||key=="general.name"||key=="general.architecture")&&kind==8){std::string v;if(!r.str(v)){delete x;std::fclose(f);return LIGHT_ERR_FORMAT;}if(key=="tokenizer.ggml.model")model=v=="gpt2";else if(key=="tokenizer.ggml.pre")pre=v=="qwen35";x->metadata.emplace(key,std::move(v));}
    else if((key=="tokenizer.ggml.bos_token_id"||key=="tokenizer.ggml.eos_token_id"||key=="tokenizer.ggml.padding_token_id")&&kind==4){uint32_t v;if(!r.u32(v)){delete x;std::fclose(f);return LIGHT_ERR_FORMAT;}if(key.find("bos_")!=std::string::npos)bos=v;else if(key.find("eos_")!=std::string::npos)eos=v;else pad=v;}
    else if(!skip_value(r,kind)){delete x;std::fclose(f);return LIGHT_ERR_FORMAT;}}
  std::fclose(f);if(!model||!pre||x->vocab.size()!=248320||merges.size()!=247587||token_types.size()!=x->vocab.size()||bos>=x->vocab.size()||eos>=x->vocab.size()||pad>=x->vocab.size()){delete x;return LIGHT_ERR_UNSUPPORTED;}
  x->ids.reserve(x->vocab.size()*2);for(uint32_t i=0;i<x->vocab.size();i++)x->ids.emplace(x->vocab[i],i);
  for(uint32_t i=0;i<token_types.size();++i)if(token_types[i]!=1u)x->specials.emplace_back(x->vocab[i],i);
  std::sort(x->specials.begin(),x->specials.end(),[](const auto&a,const auto&b){return a.first.size()>b.first.size();});
  x->ranks.reserve(merges.size()*2);for(uint32_t i=0;i<merges.size();i++)x->ranks.emplace(std::move(merges[i]),i);
  t->internal=x;t->vocabulary_size=(uint32_t)x->vocab.size();t->bos_token=bos;t->eos_token=eos;t->padding_token=pad;return LIGHT_OK;
}
extern "C" light_status light_tokenize(const light_tokenizer *t,const char *text,uint32_t *tokens,uint32_t cap,uint32_t *count,int add_bos){if(!t||!t->internal||!text||!count)return LIGHT_ERR_ARGUMENT;const impl&x=*static_cast<const impl*>(t->internal);uint32_t n=0;if(add_bos){if(tokens&&n<cap)tokens[n]=t->bos_token;n++;}for(const std::string&p:split_ascii(text))for(const std::string&s:bpe(x,p)){auto f=x.ids.find(s);if(f==x.ids.end())return LIGHT_ERR_FORMAT;if(tokens&&n<cap)tokens[n]=f->second;n++;}*count=n;return n<=cap?LIGHT_OK:LIGHT_ERR_NOMEM;}
extern "C" light_status light_tokenize_special(const light_tokenizer *t,const char *text,uint32_t *tokens,uint32_t cap,uint32_t *count,int add_bos){if(!t||!t->internal||!text||!count)return LIGHT_ERR_ARGUMENT;const impl&x=*static_cast<const impl*>(t->internal);uint32_t n=0;auto emit=[&](uint32_t token){if(tokens&&n<cap)tokens[n]=token;n++;};auto plain=[&](const std::string&s){for(const std::string&p:split_ascii(s))for(const std::string&z:bpe(x,p)){auto f=x.ids.find(z);if(f==x.ids.end())return false;emit(f->second);}return true;};if(add_bos)emit(t->bos_token);std::string input(text);size_t begin=0,at=0;while(at<input.size()){const std::pair<std::string,uint32_t>*hit=nullptr;if(input[at]=='<')for(const auto&special:x.specials)if(special.first.size()<=input.size()-at&&!input.compare(at,special.first.size(),special.first)){hit=&special;break;}if(!hit){++at;continue;}if(!plain(input.substr(begin,at-begin)))return LIGHT_ERR_FORMAT;emit(hit->second);at+=hit->first.size();begin=at;}if(!plain(input.substr(begin)))return LIGHT_ERR_FORMAT;*count=n;return n<=cap?LIGHT_OK:LIGHT_ERR_NOMEM;}
extern "C" light_status light_token_piece(const light_tokenizer *t,uint32_t token,char *text,uint32_t cap,uint32_t *bytes){if(!t||!t->internal||!bytes||token>=t->vocabulary_size)return LIGHT_ERR_ARGUMENT;const impl&x=*static_cast<const impl*>(t->internal);std::string decoded;if(!decode_piece(x.vocab[token],decoded))return LIGHT_ERR_FORMAT;*bytes=(uint32_t)decoded.size();if(!text||cap<decoded.size())return LIGHT_ERR_NOMEM;std::memcpy(text,decoded.data(),decoded.size());return LIGHT_OK;}
extern "C" light_status light_token_lookup(const light_tokenizer *t,const char *piece,uint32_t *token){if(!t||!t->internal||!piece||!token)return LIGHT_ERR_ARGUMENT;const impl&x=*static_cast<const impl*>(t->internal);auto i=x.ids.find(piece);if(i==x.ids.end())return LIGHT_ERR_FORMAT;*token=i->second;return LIGHT_OK;}
extern "C" light_status light_tokenizer_metadata(const light_tokenizer *t,const char *key,const char **value){if(!t||!t->internal||!key||!value)return LIGHT_ERR_ARGUMENT;const impl&x=*static_cast<const impl*>(t->internal);auto i=x.metadata.find(key);if(i==x.metadata.end())return LIGHT_ERR_FORMAT;*value=i->second.c_str();return LIGHT_OK;}
