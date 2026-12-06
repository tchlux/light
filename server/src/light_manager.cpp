#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <windows.h>
#include <shellapi.h>
#include <psapi.h>
#include <winhttp.h>
#include <sddl.h>
#include "httplib.h"
#include "json.hpp"
#include "light_game_detector.h"
#include "light_model_route.h"
#include "light_manager_lifecycle.h"
#include "light_manager_config.h"
#include "light_manager_request_id.h"
#include "light_manager_usage.h"
#include "light_memory_policy.h"
#include "light_adapter_memory.h"
#include <atomic>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>
#include <memory>
#include <cstdio>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <deque>
using json = nlohmann::json;
namespace fs = std::filesystem;
static std::wstring wide(const std::string &s) {
  int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),(int)s.size(),nullptr,0);
  std::wstring r(n,L'\0'); if(n) MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),(int)s.size(),r.data(),n); return r;
}
static std::string narrow(const std::wstring &s) {
  int n=WideCharToMultiByte(CP_UTF8,0,s.data(),(int)s.size(),nullptr,0,nullptr,nullptr);
  std::string r(n,'\0'); if(n) WideCharToMultiByte(CP_UTF8,0,s.data(),(int)s.size(),r.data(),n,nullptr,nullptr); return r;
}
static std::wstring quote(const std::wstring &s) {
  std::wstring r=L"\""; unsigned slashes=0;
  for(auto c:s) { if(c==L'\\'){++slashes;continue;} r.append(slashes*(c==L'"'?2:1),L'\\');slashes=0;if(c==L'"')r+=L'\\';r+=c; }
  r.append(slashes*2,L'\\');return r+L'"';
}
static DWORD priority_class(const std::string &value) {
  if (value == "idle") return IDLE_PRIORITY_CLASS;
  if (value == "below_normal") return BELOW_NORMAL_PRIORITY_CLASS;
  if (value == "above_normal") return ABOVE_NORMAL_PRIORITY_CLASS;
  if (value == "high") return HIGH_PRIORITY_CLASS;
  return NORMAL_PRIORITY_CLASS;
}
static bool apply_priority(HANDLE process, const std::string &value) {
  return process && SetPriorityClass(process, priority_class(value));
}
static std::string utc() { SYSTEMTIME t;GetSystemTime(&t);char s[40];std::snprintf(s,sizeof(s),"%04u-%02u-%02uT%02u:%02u:%02u.%03uZ",t.wYear,t.wMonth,t.wDay,t.wHour,t.wMinute,t.wSecond,t.wMilliseconds);return s; }
static constexpr wchar_t object3d_gpu_mutex[] = L"Global\\LightVisionGpuLease";
static HANDLE handoff_mutex(const std::wstring &name) {
  PSECURITY_DESCRIPTOR descriptor=nullptr;
  if(!ConvertStringSecurityDescriptorToSecurityDescriptorW(
         L"D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00100001;;;AU)",SDDL_REVISION_1,&descriptor,nullptr)) return nullptr;
  SECURITY_ATTRIBUTES attributes{sizeof(attributes),descriptor,FALSE};
  HANDLE handle=CreateMutexExW(&attributes,name.c_str(),0,SYNCHRONIZE|MUTEX_MODIFY_STATE);
  LocalFree(descriptor);
  return handle;
}
static bool mutex_held(HANDLE handle) {
  // A zero-time wait acquires an idle mutex. The other manager can mistake
  // that probe for an Object3D reservation. Observe ownership without taking it.
  struct mutant_basic_information { LONG count; BOOLEAN owned, abandoned; };
  using query_fn=LONG (NTAPI *)(HANDLE, ULONG, void *, ULONG, ULONG *);
  static const auto query=reinterpret_cast<query_fn>(
    GetProcAddress(GetModuleHandleW(L"ntdll.dll"),"NtQueryMutant"));
  mutant_basic_information info{};
  if(query && query(handle,0,&info,sizeof(info),nullptr)>=0) return info.count<=0;

  const DWORD result=WaitForSingleObject(handle,10);
  if(result!=WAIT_OBJECT_0 && result!=WAIT_ABANDONED) return true;
  ReleaseMutex(handle);
  return false;
}
struct object3d_gpu_gate {
  HANDLE handle=handoff_mutex(object3d_gpu_mutex);
  bool owned=false;
  bool try_acquire() {
    if(!handle) return false;
    const DWORD result=WaitForSingleObject(handle,0);
    owned=result==WAIT_OBJECT_0 || result==WAIT_ABANDONED;
    return owned;
  }
  ~object3d_gpu_gate(){if(owned)ReleaseMutex(handle);if(handle)CloseHandle(handle);}
};
struct event_log {
  fs::path path; std::mutex mutex;
  void emit(const std::string &event,json data={}) {
    std::lock_guard<std::mutex> l(mutex); std::error_code ec;
    if(fs::exists(path,ec)&&fs::file_size(path,ec)>4*1024*1024){fs::remove(path.string()+".previous",ec);fs::rename(path,path.string()+".previous",ec);}
    std::ofstream f(path,std::ios::app);f<<json({{"utc",utc()},{"event",event},{"data",data}}).dump()<<'\n';
  }
};
struct upstream {
  HINTERNET session=nullptr,connection=nullptr;
  std::atomic<HINTERNET> request{nullptr}; std::atomic<bool> aborted{false};
  std::function<bool()> disconnected;
  bool worker_request=true;
  ~upstream(){cancel();if(connection)WinHttpCloseHandle(connection);if(session)WinHttpCloseHandle(session);}
  void cancel(){aborted=true;auto h=request.exchange(nullptr);if(h)WinHttpCloseHandle(h);}
  bool open(int port,const std::string &method,const std::string &path,int timeout_ms=0) {
    session=WinHttpOpen(L"Light manager",WINHTTP_ACCESS_TYPE_NO_PROXY,WINHTTP_NO_PROXY_NAME,WINHTTP_NO_PROXY_BYPASS,0);
    if(!session)return false;WinHttpSetTimeouts(session,1000,1000,5000,timeout_ms);
    connection=WinHttpConnect(session,L"127.0.0.1",(INTERNET_PORT)port,0);
    auto h=connection?WinHttpOpenRequest(connection,wide(method).c_str(),wide(path).c_str(),nullptr,WINHTTP_NO_REFERER,WINHTTP_DEFAULT_ACCEPT_TYPES,0):nullptr;
    if(!h)return false;DWORD disabled=WINHTTP_DISABLE_REDIRECTS|WINHTTP_DISABLE_COOKIES;WinHttpSetOption(h,WINHTTP_OPTION_DISABLE_FEATURE,&disabled,sizeof(disabled));request=h;return true;
  }
  bool send(const std::wstring &headers,DWORD length) {auto h=request.load();return h&&!aborted&&WinHttpSendRequest(h,headers.c_str(),(DWORD)headers.size(),WINHTTP_NO_REQUEST_DATA,0,length,0);}
  bool receive(){auto h=request.load();return h&&!aborted&&WinHttpReceiveResponse(h,nullptr);}
  DWORD status(){DWORD s=502,n=sizeof(s);auto h=request.load();if(h)WinHttpQueryHeaders(h,WINHTTP_QUERY_STATUS_CODE|WINHTTP_QUERY_FLAG_NUMBER,nullptr,&s,&n,nullptr);return s;}
  std::string header(DWORD which){wchar_t buf[5120];DWORD n=sizeof(buf);auto h=request.load();return h&&WinHttpQueryHeaders(h,which,nullptr,buf,&n,nullptr)?narrow(std::wstring(buf,n/sizeof(wchar_t))):"";}
};
static json small_request(int port,const char *method,const char *path) {
  upstream u;if(!u.open(port,method,path,1000)||!u.send(L"",0)||!u.receive())return nullptr;
  std::string body;char b[8192];DWORD n;
  while(WinHttpReadData(u.request.load(),b,sizeof(b),&n)&&n){body.append(b,n);if(body.size()>2*1024*1024)return nullptr;}
  return json::parse(body,nullptr,false);
}
static void add_prefill_metrics(json &sample,const json &previous,uint64_t elapsed,bool inkling) {
  sample["prefill_tokens_per_second"]=nullptr;
  sample["prefill_plus_completion_tokens_per_second"]=nullptr;
  sample["prefill_throughput_window_ms"]=nullptr;
  sample["prefill_cache_hit_pct"]=nullptr;
  if(!sample.contains("prefill_evaluated_tokens") || !sample.contains("prefix_actual_reuse_tokens")) return;

  const auto evaluated=sample.at("prefill_evaluated_tokens").get<uint64_t>();
  // Qwen's prefix total already includes clones. Inkling reports them separately.
  const auto reused=sample.at("prefix_actual_reuse_tokens").get<uint64_t>()+
    (inkling ? sample.value("ordinary_prefill_reused_tokens",uint64_t(0)) : 0);
  sample["prefill_reused_tokens"]=reused;
  if(evaluated || reused)
    sample["prefill_cache_hit_pct"]=100.0*reused/(double(evaluated)+reused);
  if(!elapsed || !previous.contains("prefill_evaluated_tokens")) return;

  const auto prior_evaluated=previous.at("prefill_evaluated_tokens").get<uint64_t>();
  if(evaluated<prior_evaluated) return;
  const auto prefill=evaluated-prior_evaluated;
  sample["prefill_tokens_per_second"]=1000.0*prefill/elapsed;
  sample["prefill_throughput_window_ms"]=elapsed;
  if(!sample.contains("generated_tokens") || !previous.contains("generated_tokens")) return;

  const auto generated=sample.at("generated_tokens").get<uint64_t>();
  const auto prior_generated=previous.at("generated_tokens").get<uint64_t>();
  if(generated>=prior_generated)
    sample["prefill_plus_completion_tokens_per_second"]=
      1000.0*(double(prefill)+(generated-prior_generated))/elapsed;
}
class light_metrics_rates {
  struct point { uint64_t ms; json counters; };
  std::deque<point> history;
  uint64_t generation=0, last_decode_ms=0;
public:
  void update(json &sample,uint64_t now,uint64_t gen,bool inkling) {
    if(gen!=generation || (!history.empty() && now-history.back().ms>3000)) {
      history.clear();
      last_decode_ms=0;
      generation=gen;
    }
    while(!history.empty() && now-history.front().ms>2000) history.pop_front();
    const auto prior=std::find_if(history.rbegin(),history.rend(),
      [now](const point &p){return now-p.ms>=1000;});
    const json empty=json::object();
    const auto &previous=prior==history.rend()?empty:prior->counters;
    const auto elapsed=prior==history.rend()?0:now-prior->ms;
    add_prefill_metrics(sample,previous,elapsed,inkling);

    if(!sample.contains("completion_tokens_per_second")) {
      sample["completion_tokens_per_second"]=nullptr;
      sample["throughput_window_ms"]=nullptr;
      if(sample.contains("generated_tokens") && previous.contains("generated_tokens")) {
        const auto tokens=sample.at("generated_tokens").get<uint64_t>();
        const auto before=previous.at("generated_tokens").get<uint64_t>();
        if(tokens>=before) {
          sample["completion_tokens_per_second"]=1000.0*(tokens-before)/elapsed;
          sample["throughput_window_ms"]=elapsed;
        }
      }
    }
    if(!sample.contains("decode_tokens_per_second")) {
      sample["decode_tokens_per_second"]=nullptr;
      sample["decode_sample_age_ms"]=nullptr;
      // Qwen counts useful decode tokens and executor time once per cohort.
      if(sample.contains("executor_decode_ns") && sample.contains("useful_decode_tokens")) {
        const auto ns=sample.at("executor_decode_ns").get<uint64_t>();
        const auto tokens=sample.at("useful_decode_tokens").get<uint64_t>();
        sample["decode_output_tokens"]=tokens;
        sample["decode_elapsed_ns"]=ns;
        const auto &first=history.empty()?empty:history.front().counters;
        const auto &latest=history.empty()?empty:history.back().counters;
        const auto before_ns=first.value("executor_decode_ns",ns);
        const auto before_tokens=first.value("useful_decode_tokens",tokens);
        if(ns>latest.value("executor_decode_ns",ns)) last_decode_ms=now;
        if(ns>before_ns && tokens>=before_tokens) {
          sample["decode_tokens_per_second"]=1e9*(tokens-before_tokens)/(ns-before_ns);
          if(last_decode_ms) sample["decode_sample_age_ms"]=now-last_decode_ms;
        }
      }
    }
    json counters=json::object();
    for(const char *key:{"generated_tokens","prefill_evaluated_tokens","executor_decode_ns","useful_decode_tokens"})
      if(auto it=sample.find(key);it!=sample.end()) counters[key]=*it;
    history.push_back({now,std::move(counters)});
  }
};
static std::string d1_schema_error(const json &payload) {
  if(!payload.is_object()||(!payload.contains("state")&&!payload.contains("media")))return "Supply a state or media.";
  if(!payload.contains("questions")||!payload["questions"].is_object()||payload["questions"].empty()||payload["questions"].size()>64)return "Supply 1 to 64 named questions.";
  if(payload.contains("media")) {
    const auto &media=payload["media"];
    if(!media.is_array()||media.size()>4||(!payload.contains("state")&&media.empty()))return "Supply up to four images or one video.";
    for(const auto &item:media) {
      if(!item.is_object())return "Each media item must be an object.";
      auto kind=item.find("type");
      if(kind!=item.end()&&*kind=="image"&&item.contains("image")&&item["image"].is_string())continue;
      if(kind==item.end()||*kind!="video"||media.size()!=1||!item.contains("video")||!item["video"].is_array()||
          item["video"].empty()||item["video"].size()>16||!item.contains("fps")||!item["fps"].is_number()||item["fps"]<=0)
        return "Supply a JPEG/PNG image or one video with 1 to 16 frames and positive fps.";
    }
  }
  for(auto it=payload["questions"].begin();it!=payload["questions"].end();++it){
    const auto &q=it.value();if(!q.is_object())return "Question '"+it.key()+"' must be an object.";
    if(!q.contains("type")||!q["type"].is_string())return "Each question needs a type.";
    const auto type=q["type"].get<std::string>();
    if(type!="noul"&&type!="choice"&&type!="score"&&type!="text"&&type!="number"&&type!="date"&&type!="box"&&type!="boxes")return "Unknown d1 question type.";
    if((type=="box"||type=="boxes")&&(!payload.contains("media")||payload["media"].size()!=1||payload["media"][0]["type"]!="image"))return "Localization needs one picture.";
    if(!q.contains("instructions")||!q["instructions"].is_string()||q["instructions"].get<std::string>().empty())return "Question '"+it.key()+"' needs non-empty instructions.";
    if(type=="choice"&&(!q.contains("criteria")||!q["criteria"].is_object()||q["criteria"].size()<2||q["criteria"].size()>20))return "Choice question '"+it.key()+"' needs 2 to 20 criteria entries.";
    if(type=="score"&&(!q.contains("criteria")||!q["criteria"].is_array()||q["criteria"].size()<2||q["criteria"].size()>10))return "Score question '"+it.key()+"' needs 2 to 10 criteria levels.";
  }
  return {};
}
struct child_process {
  HANDLE process=nullptr,job=nullptr; DWORD pid=0;
  std::thread output_reader;
  ~child_process(){close();}
  bool running()const{return process&&WaitForSingleObject(process,0)==WAIT_TIMEOUT;}
  void close(){if(job){TerminateJobObject(job,0);CloseHandle(job);job=nullptr;}if(output_reader.joinable())output_reader.join();if(process){CloseHandle(process);process=nullptr;}pid=0;}
  bool spawn(const fs::path &exe,const std::vector<std::wstring> &args,const fs::path &cwd,const fs::path &output) {
    close();job=CreateJobObjectW(nullptr,nullptr);if(!job)return false;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if(!SetInformationJobObject(job,JobObjectExtendedLimitInformation,&limits,sizeof(limits)))return false;
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};HANDLE pipe_read=nullptr,log=nullptr;
    if(!CreatePipe(&pipe_read,&log,&sa,65536))return false;SetHandleInformation(pipe_read,HANDLE_FLAG_INHERIT,0);
    HANDLE input=CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,0,nullptr);
    if(input==INVALID_HANDLE_VALUE){CloseHandle(pipe_read);CloseHandle(log);return false;}
    STARTUPINFOW si{};si.cb=sizeof(si);si.dwFlags=STARTF_USESTDHANDLES;si.hStdOutput=si.hStdError=log;si.hStdInput=input;
    std::wstring cmd=quote(exe.wstring());for(auto&a:args)cmd+=L" "+quote(a);
    PROCESS_INFORMATION pi{};BOOL ok=CreateProcessW(exe.c_str(),cmd.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW|CREATE_SUSPENDED,nullptr,cwd.c_str(),&si,&pi);
    CloseHandle(log);CloseHandle(input);if(!ok){CloseHandle(pipe_read);return false;}
    if(!AssignProcessToJobObject(job,pi.hProcess)){TerminateProcess(pi.hProcess,1);CloseHandle(pi.hProcess);CloseHandle(pi.hThread);CloseHandle(pipe_read);return false;}
    output_reader=std::thread([pipe_read,output]{char buf[8192];DWORD n=0;uint64_t size=0;std::ofstream f(output,std::ios::binary|std::ios::trunc);while(ReadFile(pipe_read,buf,sizeof(buf),&n,nullptr)&&n){if(size+n>8*1024*1024){f.close();std::error_code ec;fs::remove(output.string()+".previous",ec);fs::rename(output,output.string()+".previous",ec);f.open(output,std::ios::binary|std::ios::trunc);size=0;}f.write(buf,n);f.flush();size+=n;}CloseHandle(pipe_read);});
    process=pi.hProcess;pid=pi.dwProcessId;ResumeThread(pi.hThread);CloseHandle(pi.hThread);return true;
  }
};
class manager {
public:
  json config;fs::path root,logs,state_path;int port=8081,upstream_port=8082,decision_port=0,vision_port=0;
  std::string service_kind="light", service_name="Light inference manager", docs_text;
  const json gpu_policy;
  std::unique_ptr<manager> cpu; // CPU decision lifecycle, independent of the GPU lease.
  std::string manager_priority="normal", child_priority="normal";
  httplib::Server http;event_log log;child_process child,diagnostics;
  std::atomic<bool> quit{false},demand{false},retry{false},paused{false};
  std::atomic<bool> engine_alive{false},engine_ready{false};
  std::atomic<bool> activity_completed{false};std::atomic<unsigned> backend_active{0},connections{0};
  std::atomic<unsigned> active{0};std::atomic<uint64_t> epoch{0},generation{0},rejections{0},cancelled{0};
  std::mutex mutex,requests_mutex;json snapshot={{"state","unloaded"}},last_metrics=nullptr,engine_health=nullptr;std::string metrics_utc;
  std::condition_variable admission_changed;
  std::atomic<bool> object3d_handoff{false};
  unsigned object3d_waiters=0;
  HANDLE object3d_turn=nullptr, object3d_residency=nullptr;
  std::vector<std::weak_ptr<upstream>> requests;
  light_manager::lifecycle controller;light_game_detector detector;
  light_manager::config_watch config_watch;
  json config_reload={{"check_interval_ms",600000},{"last_check_ms",0},
    {"last_reload_ms",0},{"error",""},{"restart_required_fields",json::array()}};
  std::thread worker,sampler;uint64_t launch_ms=0,stop_ms=0;
  uint64_t last_stop_completed_ms=0,last_force_stop_ms=0;
  DWORD last_exit_code=STILL_ACTIVE;std::string last_error,last_stop_reason;
  std::wstring original_path;uint64_t metrics_generation=0,metrics_ms=0;
  fs::path memory_path;
  json memory_requested=nullptr, memory_applied=nullptr;
  bool memory_valid=true;
  uint64_t inkling_pool_tokens=16384; // controller-thread preflight result
  uint64_t inkling_peer_headroom_mib=0;
  std::atomic<bool> loaded_inkling{false}, requested_inkling{false};
  // Protect the first retry interval of a newly loaded model from competing model names.
  bool model_admitted=false;
  uint64_t model_ready_since=0;
  std::atomic<bool> memory_reload{false};
  std::atomic<bool> memory_blocked{false};
  std::atomic<bool> memory_object3d{false};
  std::atomic<bool> memory_disabled{false};
  std::atomic<bool> load_requested{false}, shared_allocation{false};
  bool wanted_shared=false;
  HANDLE startup_gate=nullptr;
  bool startup_owned=false;
  uint64_t memory_poll_ms=0;
  std::atomic<uint64_t> memory_quiet_ms{0};
  std::string memory_error;
  light_adapter_memory adapter_memory;
  json adapter_snapshot=nullptr;
  std::atomic<bool> adapter_pressure{false};
  std::atomic<uint64_t> host_available{0};
  std::atomic<bool> overflow_host_blocked{false};
  std::atomic<bool> host_draining{false};
  bool decision_worker_present=false; // Updated by the Light controller from its d1 peer.
  std::atomic<uint64_t> pressure_context_ceiling{200704};
  explicit manager(json cfg,fs::path cfgpath):config(std::move(cfg)),root(cfgpath.parent_path()),
      gpu_policy(light_manager::read_gpu_policy(config,root)),detector(detector_options()),
      config_watch(cfgpath,config,GetTickCount64(),config.value("test_mode",false)?config.value("config_check_ms",uint64_t(600000)):600000) {
    port=config.value("port",8081);upstream_port=config.value("upstream_port",8082);
    service_kind=config.value("service_kind",std::string("light"));
    if(service_kind=="light") {
      decision_port=config.value("decision_api_port",0);
      vision_port=config.value("object3d_gateway_port",0);
      for (const auto peer : {decision_port,vision_port})
        if (peer<0||peer>65535||peer==port||peer==upstream_port)
          throw std::runtime_error("Set distinct, valid loopback peer ports");
      if (decision_port&&decision_port==vision_port)
        throw std::runtime_error("Decision and vision peer ports must differ");
    }
    loaded_inkling = requested_inkling = config.contains("inkling_engine");
    service_name=config.value("service_name",service_kind=="d1"?"d1 decision manager":"Light inference manager");
    manager_priority=config.value("manager_priority",std::string("normal"));
    child_priority=config.value("child_priority",std::string("normal"));
    const std::string configured_logs=config.value("logs_dir",std::string());
    logs=configured_logs.empty()?root/"logs":fs::path(configured_logs);
    fs::create_directories(logs);state_path=root/"manager-state.json";log.path=logs/"manager.jsonl";
    if (config.contains("memory_policy_file")) {
      memory_path = fs::path(config.at("memory_policy_file").get<std::string>());
      startup_gate = CreateMutexW(nullptr, FALSE, wide("Global\\LightGpuStartup-" + std::to_string(std::hash<std::wstring>{}(memory_path.wstring()))).c_str());
      if (!startup_gate) throw std::runtime_error("Cannot create GPU startup gate");
      refresh_memory(false);
      const int gateway_port=config.value("object3d_gateway_port",0);
      if(gateway_port) {
        object3d_turn=handoff_mutex(L"Global\\LightVisionTurn-"+std::to_wstring(gateway_port));
        object3d_residency=handoff_mutex(object3d_gpu_mutex);
        if(!object3d_turn||!object3d_residency) throw std::runtime_error("Cannot create Object3D handoff mutexes");
      }
    }
    const std::string configured_docs=config.value("docs_file",std::string());
    if(!configured_docs.empty()) { std::ifstream docs(configured_docs,std::ios::binary); if(docs) docs_text.assign((std::istreambuf_iterator<char>(docs)),std::istreambuf_iterator<char>()); }
    DWORD n=GetEnvironmentVariableW(L"PATH",nullptr,0);original_path.resize(n);GetEnvironmentVariableW(L"PATH",original_path.data(),n);if(n)original_path.resize(n-1);
    std::ifstream f(state_path);if(f){json s=json::parse(f,nullptr,false);if(!s.is_object())throw std::runtime_error("invalid persisted manager state");paused=s.value("paused",false);generation=s.value("generation",uint64_t(0));}
    const auto timers=light_manager::apply_gpu_timers(light_manager::read_timers(config,config),gpu_policy,service_kind=="light");
    controller.reconfigure(timers);
    config_reload["idle_ms"]=timers.idle_ms;
    config_reload["check_interval_ms"]=config.value("test_mode",false)?config.value("config_check_ms",uint64_t(600000)):600000;
    const auto inkling_limit=config.value("inkling_request_ceiling_tokens",uint64_t(1048576));
    if (!inkling_limit || inkling_limit>1048576) throw std::runtime_error("Inkling request ceiling must be 1..1048576");
    if (config.contains("cpu_manager_config")) {
      auto path = root / config.at("cpu_manager_config").get<std::string>();
      std::ifstream input(path);
      json cpu_config;
      input >> cpu_config;
      cpu = std::make_unique<manager>(std::move(cpu_config), path);
      if(cpu->gpu_policy != gpu_policy)
        throw std::runtime_error("The d1 CPU and GPU workers must use the same GPU priority policy");
      cpu->paused = paused.load();
    }
    const unsigned pool_limit=config.contains("inkling_engine") ? 400 : cpu ? 40 : 16;
    http.new_task_queue=[pool_limit] {return new httplib::ThreadPool(std::min(36u,pool_limit),pool_limit,pool_limit);};
    http.set_payload_max_length(512ull*1024*1024);http.set_read_timeout(10);http.set_write_timeout(5);http.set_keep_alive_max_count(4);
    setup_routes();
  }
  light_game_detector::options detector_options(){light_game_detector::options o;o.discover_steam=!config.value("test_mode",false);for(auto&x:config.value("game_executables",json::array()))o.explicit_executables.push_back(wide(x.get<std::string>()));for(auto&x:config.value("game_exclusions",json::array()))o.excluded_executables.push_back(wide(x.get<std::string>()));return o;}
  uint64_t gpu_policy_ms(const char *key, uint64_t fallback) const {
    return gpu_policy.is_null() ? fallback : gpu_policy.at(key).get<uint64_t>();
  }
  void refresh_config(uint64_t now);
  json memory_status() {
    std::lock_guard<std::mutex> lock(mutex);
    json result={{"enabled", !memory_path.empty()}, {"requested", memory_requested},
      {"shared_context_ceiling_tokens", config.value("shared_context_ceiling_tokens",8192)},
      {"applied", memory_applied}, {"pending", !memory_valid || memory_requested!=memory_applied},
      {"decisions_disabled", memory_disabled.load()}, {"state", snapshot.value("state","unloaded")},
      {"error", memory_error}, {"engine_ready", engine_ready.load()}, {"engine_running", engine_alive.load()}};
    result["load_requested"]=load_requested.load() ||
      (object3d_waiters!=0 && !memory_disabled && !paused && !quit);
    result["host_available_bytes"]=host_available.load();
    result["host_draining"]=host_draining.load();
    if(cpu) {
      result["cpu_engine_running"]=cpu->engine_alive.load();
      result["gpu_host_blocked"]=overflow_host_blocked.load();
      result["gpu_accepting"]=snapshot.value("state","unloaded")=="ready" && engine_ready &&
        !paused && !quit && !memory_blocked && !adapter_pressure && !object3d_handoff && !overflow_host_blocked;
    }
    result["shared_allocation"]=shared_allocation.load();
    result["adapter_memory"]=adapter_snapshot;
    result["pressure_context_ceiling_tokens"]=pressure_context_ceiling.load();
    if (engine_health.is_object()) {
      result["effective_context_tokens"] = engine_ready ? engine_health.value("max_context_tokens", json(nullptr)) : json(nullptr);
      result["pool_capacity_tokens"] = engine_ready ? engine_health.value("kv_capacity_tokens", json(nullptr)) : json(nullptr);
      result["backend_snapshot_stale"] = !engine_ready;
      result["backend_health"] = engine_health;
    }
    return result;
  }
  void sample_host_memory(bool running) {
    MEMORYSTATUSEX host{sizeof(host)};
    const bool valid=GlobalMemoryStatusEx(&host)!=FALSE;
    host_available=valid?host.ullAvailPhys:0;
    const auto minimum=config.value(running?"gpu_host_run_free_mib":"gpu_host_start_free_mib",uint64_t(0));
    overflow_host_blocked=cpu && minimum && (!valid || host_available/1048576<minimum);
    if(!running) {host_draining=false;return;}
    const auto drain=config.value("shared_host_drain_mib",uint64_t(0));
    if(drain && valid && loaded_inkling && decision_worker_present && shared_allocation && engine_ready &&
       host_available/1048576<drain && !host_draining.exchange(true))
      log.emit("host_memory_drain",{{"available_bytes",host_available.load()},{"floor_mib",drain}});
  }
  void refresh_memory(bool running) {
    if (memory_path.empty()) return;
    std::lock_guard<std::mutex> lock(mutex);
    try {
      // Allow an atomic replacement while the peer reads the previous revision.
      HANDLE file=CreateFileW(memory_path.c_str(),GENERIC_READ,
        FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,0,nullptr);
      if(file==INVALID_HANDLE_VALUE)throw std::runtime_error("Cannot read memory policy");
      char buffer[8193];DWORD size=0;
      bool read=ReadFile(file,buffer,sizeof(buffer),&size,nullptr);CloseHandle(file);
      if(!read || size==sizeof(buffer))throw std::runtime_error("Memory policy is unreadable or too large");
      json policy=json::parse(buffer,buffer+size);
      for(auto key:{"profile","max_context_tokens","min_context_tokens","headroom_mib","revision","d1_reserve_mib"})
        if(!policy.contains(key))throw std::runtime_error(std::string("Missing persisted memory policy field: ")+key);
      auto fields=policy; fields.erase("revision"); fields.erase("d1_reserve_mib");
      (void)light_memory::validate(fields, light_memory::defaults());
      if (!policy.contains("revision") || !policy["revision"].is_number_unsigned() ||
          !policy["d1_reserve_mib"].is_number_unsigned() ||
          policy["d1_reserve_mib"].get<uint64_t>()<5120 || policy["d1_reserve_mib"].get<uint64_t>()>16384)
        throw std::runtime_error("Invalid persisted GPU reservation");
      if (policy != memory_requested) {
        memory_requested=policy; memory_quiet_ms=0;
        if (running) memory_reload=true;
      }
      memory_valid=true; memory_error.clear();
      if (!running) memory_applied=memory_requested;
      memory_object3d=policy["profile"]=="object3d";
      memory_disabled=memory_object3d || (service_kind=="d1" && policy["profile"]=="completions");
      memory_blocked = memory_requested != memory_applied || memory_disabled;
    } catch (const std::exception & e) {
      memory_valid=false; memory_blocked=true; memory_error=e.what();
    }
  }
  void release_startup_gate() {
    if (startup_owned) { ReleaseMutex(startup_gate); startup_owned=false; }
  }
  void memory_control(const httplib::Request & req, httplib::Response & res) {
    if (service_kind!="light" || memory_path.empty()) {error(res,"memory_control_unavailable",404);return;}
    if (req.remote_addr!="127.0.0.1" && req.remote_addr!="::1") {error(res,"local_control_only",403);return;}
    if (req.method=="GET") {
      auto result=memory_status();
      result["d1"]=small_request(config.value("memory_peer_port",8091),"GET","/manager/memory");
      res.set_content(result.dump(),"application/json");return;
    }
    try {
      if (req.body.size()>4096) throw std::invalid_argument("Memory control body exceeds 4096 bytes");
      std::lock_guard<std::mutex> lock(mutex);
      if (!memory_valid) throw std::invalid_argument("Repair the persisted memory policy before updating it");
      auto next=light_memory::validate(json::parse(req.body),memory_requested);
      object3d_gpu_gate gpu_gate;
      if((object3d_turn && mutex_held(object3d_turn)) || !gpu_gate.try_acquire()) {error(res,"object3d_gpu_busy",409);return;}
      if(next["profile"]=="shared" && next.at("min_context_tokens").get<uint64_t>()>
          config.value("shared_context_ceiling_tokens",uint64_t(8192)))
        throw std::invalid_argument("Shared minimum exceeds the qualified shared context ceiling");
      next["revision"]=memory_requested.at("revision").get<uint64_t>()+1;
      auto temp=memory_path;temp+=L".tmp";
      {std::ofstream file(temp);file<<next.dump(2);file.flush();if(!file)throw std::runtime_error("Memory policy write failed");}
      if(!MoveFileExW(temp.c_str(),memory_path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("Memory policy commit failed");
      memory_requested=next;memory_blocked=true;memory_quiet_ms=0;
      pressure_context_ceiling=200704;
      if(engine_alive)memory_reload=true;
      log.emit("memory_policy_requested",next);
      res.status=202;res.set_content(json({{"requested",next},{"pending",true}}).dump(),"application/json");
    } catch (const nlohmann::json::exception & e) {error(res,"invalid_memory_policy",400);auto body=json::parse(res.body);body["error"]["message"]=e.what();res.set_content(body.dump(),"application/json");}
      catch (const std::invalid_argument & e) {error(res,"invalid_memory_policy",400);auto body=json::parse(res.body);body["error"]["message"]=e.what();res.set_content(body.dump(),"application/json");}
  }
  void persist_state(){auto tmp=state_path;tmp+=L".tmp";{std::ofstream f(tmp);f<<json({{"paused",paused.load()},{"generation",generation.load()}}).dump();f.flush();if(!f)throw std::runtime_error("manager state write failed");}if(!MoveFileExW(tmp.c_str(),state_path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))throw std::runtime_error("manager state commit failed");}
  void pause(bool value){if(cpu)cpu->pause(value);paused=value;{std::lock_guard<std::mutex> l(mutex);persist_state();}if(value)abort_requests();log.emit(value?"manual_pause":"manual_resume");}
  void abort_requests(){++epoch;std::lock_guard<std::mutex> l(requests_mutex);for(auto &w:requests)if(auto u=w.lock())if(u->worker_request||quit)u->cancel();cancelled+=active.load();}
  const char *memory_block_code() const {
    if(memory_object3d) return "object3d_gpu_reserved";
    return memory_disabled?"memory_profile_disabled":"memory_policy_transition";
  }
  json guidance_for(const std::string &code,int status) const {
    if(code=="host_memory_drain") return {{"next_action","Shared Inkling is releasing host RAM. Retry after the worker unloads."},{"retryable",true},{"retry_after_seconds",5},{"documentation_url","/docs"},{"status_url","/manager/status"}};
    if(code=="object3d_handoff" || code=="object3d_wait_timeout" || code=="object3d_queue_full")
      return {{"next_action","Object3D is using the GPU or the text models are starting. Retry after five seconds."},
              {"retryable",true},{"retry_after_seconds",5},
              {"documentation_url","/docs"},{"status_url","/manager/status"}};
    if(code=="object3d_gpu_reserved" || code=="object3d_gpu_busy")
      return {{"next_action","Object3D has reserved the GPU. Stop its worker before selecting another profile on port 8081."},
              {"retryable",false},{"retry_after_seconds",0},
              {"documentation_url","/docs"},{"status_url","/manager/status"}};
    if (code=="memory_policy_transition" || code=="memory_profile_disabled")
      return {{"next_action",code=="memory_profile_disabled"?
        (cpu ? "The completions profile reserves the GPU for Light. Decisions continue on CPU." : "Decisions are disabled by the completions memory profile. The local operator must select shared at POST /manager/memory on port 8081."):
        "Memory policy is changing or unavailable. Read GET /manager/memory on localhost and retry the original request after five seconds once the policy is applied."},
        {"retryable",code=="memory_policy_transition"},{"retry_after_seconds",code=="memory_policy_transition"?5:0},
        {"documentation_url","/docs"},{"status_url","/manager/status"}};
    if(service_kind!="d1") return light_manager::guidance(code,status);
    const bool retryable=code=="engine_loading"||code=="scorer_process_unavailable"||code=="upstream_unavailable"||code=="manager_busy"||code=="scorer_busy"||code=="decision_queue_full";
    std::string action="Read GET /docs and GET /manager/status. Preserve the error and timestamp before retrying.";
    if(code=="decision_queue_full") action="The CPU decision queue is full. Retry the original request after five seconds.";
    if(code=="engine_unloaded") action="The d1 model is unloaded. Submit the actual POST /v1/decide request to request a load; status and health polls never start it.";
    else if(code=="engine_loading") action="The d1 model is loading. Retry the same POST /v1/decide request after 5 seconds; requests are not saved or replayed.";
    else if(code=="gaming_active") action="d1 is unloaded while a game is running or during the game exit cooldown. Wait for the cooldown, then submit a new decision.";
    else if(code=="manually_paused") action="The d1 service is paused. Ask the operator to POST /manager/resume from localhost, then submit a new decision.";
    else if(code=="engine_faulted") action="Read GET /manager/status and the latest manager and scorer logs. Correct the fault, then use POST /manager/retry from localhost. Do not treat an incomplete result as success.";
    else if(code=="scorer_process_unavailable") action="The scorer process exited or is unavailable. Read GET /manager/status and the latest managed-engine log. If loading is still in progress, retry after 5 seconds. For a persistent fault, correct it and use POST /manager/retry from localhost.";
    else if(code=="manager_busy"||code=="scorer_busy") action="The d1 scorer is single-flight. Reduce concurrent requests and retry after 5 seconds.";
    else if(code=="engine_stopping") action="The model is stopping to release GPU memory. Wait for GET /manager/status to leave stopping, then submit a new decision. The interrupted request is not replayed.";
    else if(code=="request_cancelled") action="The request was cancelled by a game event, pause, or shutdown. Treat the result as incomplete. After the block clears, submit a new decision only if it is still needed.";
    else if(code=="local_control_only") action="Manager controls are restricted to localhost. Run the control request on this machine or ask the operator to use the local PowerShell session.";
    else if(code=="model_listing_unavailable") action="GET /v1/models is not implemented. Configure model LiquidAI/d1-2B explicitly and use POST /v1/decide.";
    else if(code=="upload_storage_unavailable") action="The manager cannot create its temporary request file. Ask the operator to check free disk space and write access to the d1 logs directory.";
    else if(code=="invalid_or_oversized_upload") action="The request body is invalid or exceeds the 16 MiB decision limit. Correct the JSON and keep the request below the documented limit.";
    else if(code=="scorer_error") action="The scorer rejected or failed this decision. Read the error message, GET /docs, GET /manager/status, and the latest managed-engine log. Correct the request or repair the scorer before retrying; do not accept a partial result.";
    else if(status==400||status==404||status==422) action="Correct the request using GET /docs. Do not retry unchanged JSON.";
    return {{"next_action",action},{"retryable",retryable},{"retry_after_seconds",retryable?5:0},{"documentation_url","/docs"},{"status_url","/manager/status"}};
  }
  void explain_body(json &body,int status) const {
    std::string code="request_failed";
    if(body.contains("error")&&body["error"].is_object()) { const auto &e=body["error"]; if(e.contains("code")&&e["code"].is_string()) code=e["code"].get<std::string>(); }
    body["guidance"]=guidance_for(code,status);
  }
  json status(){std::lock_guard<std::mutex> l(mutex);return status_locked();}
  json status_locked(){auto s=snapshot;s["config_reload"]=config_reload;if(engine_health.is_object()&&engine_health.contains("dflash")){s["dflash"]=engine_health["dflash"];s["dflash_snapshot_stale"]=!engine_ready||!engine_alive;}s["memory_policy_pending"]=!memory_valid||memory_requested!=memory_applied;s["adapter_memory"]=adapter_snapshot;s["memory_pressure"]=adapter_pressure.load();s["host_draining"]=host_draining.load();s["memory_profile_disabled"]=memory_disabled.load();s["memory_policy"]=memory_requested;s["object3d_gateway_port"]=config.value("object3d_gateway_port",0);s["object3d_handoff"]=object3d_handoff.load();s["object3d_waiters"]=object3d_waiters;s["engine_running"]=engine_alive.load();s["service_name"]=service_name;s["service_kind"]=service_kind;s["active_requests"]=active.load();s["backend_active_requests"]=backend_active.load();s["generation"]=generation.load();s["rejections"]=rejections.load();s["cancelled_by_manager"]=cancelled.load();s["last_startup_error"]=last_error;s["engine_path"]=config.value(loaded_inkling?"inkling_engine":"engine","");if(config.contains("inkling_engine")){s["selected_model"]=loaded_inkling?"Inkling-2-Mini":"Qwen3.8-27B";s["requested_model"]=requested_inkling?"Inkling-2-Mini":"Qwen3.8-27B";}s["upstream_port"]=upstream_port;s["last_exit_code"]=last_exit_code==STILL_ACTIVE?json(nullptr):json(last_exit_code);s["last_stop_reason"]=last_stop_reason;s["last_stop_completed_ms"]=last_stop_completed_ms;s["last_force_stop_ms"]=last_force_stop_ms;s["manager_priority"]=manager_priority;s["child_priority"]=child_priority;s["documentation_url"]="/docs";s["next_action"]=object3d_handoff?json("Text requests wait for the GPU handoff."):(memory_blocked||adapter_pressure)?guidance_for(memory_block_code(),503)["next_action"]:s.value("state","unloaded")=="ready"?json("Submit inference requests. On failure, read guidance and GET /docs."):guidance_for(light_manager::state_code(s.value("state","unloaded")),503)["next_action"];PROCESS_MEMORY_COUNTERS_EX m{};if(GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&m,sizeof(m))){s["private_bytes"]=m.PrivateUsage;s["working_set_bytes"]=m.WorkingSetSize;}return s;}
  void error(httplib::Response &res,const std::string &code,int status=503){res.status=status;auto body=json({{"error",{{"code",code},{"type",status<500?"invalid_request_error":"server_error"},{"message",code}}}});body["guidance"]=guidance_for(code,status);if(body["guidance"]["retryable"]==true)res.set_header("Retry-After","5");res.set_header("Connection","close");res.set_content(body.dump(),"application/json");}
  struct lease {manager *m;bool work,accepted=false;uint64_t epoch,generation;lease(manager *p,bool w,uint64_t e,uint64_t g):m(p),work(w),epoch(e),generation(g){}~lease(){if(work){if(accepted)m->activity_completed=true;--m->active;}--m->connections;}};
  bool wait_for_text_turn(std::unique_lock<std::mutex> &lock,const httplib::Request &req,httplib::Response &res) {
    if(object3d_waiters>=8 || connections+object3d_waiters>=12) {
      ++rejections;error(res,"object3d_queue_full",429);return false;
    }
    ++object3d_waiters;
    struct waiter { unsigned &count; ~waiter(){--count;} } pending{object3d_waiters};
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(gpu_policy_ms("handoff_timeout_ms",600000));
    for(;;) {
      if(req.is_connection_closed && req.is_connection_closed()) return false;
      auto state=snapshot.value("state","unloaded");
      if(quit||paused||memory_disabled||snapshot.value("game_priority_active",false)||snapshot.value("circuit_open",false)) return true;
      if(!object3d_handoff && !memory_blocked && !adapter_pressure) {
        if(state=="ready" && engine_ready) return true;
        if(state!="stopping") demand=true;
      }
      if(std::chrono::steady_clock::now()>=deadline) {
        ++rejections;error(res,"object3d_wait_timeout");return false;
      }
      admission_changed.wait_for(lock,std::chrono::milliseconds(200));
    }
  }
  std::shared_ptr<lease> admit(const httplib::Request &req,httplib::Response &res,bool wake,std::optional<bool> route={}){
    std::unique_lock<std::mutex> l(mutex);
    if(snapshot.value("game_priority_active",false)){++rejections;error(res,"gaming_active");return {};}
    if(host_draining){error(res,"host_memory_drain");return {};}
    if(req.path=="/internal/d1/overflow" && (object3d_handoff || !engine_ready)) {error(res,"engine_unavailable");return {};}
    if(wake && !memory_disabled && (object3d_handoff || object3d_waiters) && !wait_for_text_turn(l,req,res)) return {};
    if(snapshot.value("game_priority_active",false)){++rejections;error(res,"gaming_active");return {};}
    auto state=snapshot.value("state","unloaded");
    if(wake && object3d_handoff && !memory_disabled){++rejections;error(res,"object3d_handoff");return {};}
    if(memory_blocked || adapter_pressure){++rejections;error(res,memory_block_code());return {};}
    if (route && !paused && !quit) {
      if (*route != loaded_inkling || requested_inkling != loaded_inkling) {
        const bool first_turn=engine_alive && !model_admitted &&
            (!engine_ready || !model_ready_since || GetTickCount64()-model_ready_since<15000);
        if (!first_turn && requested_inkling == loaded_inkling) requested_inkling = *route;
        demand=true;
        error(res,"engine_loading");
        return {};
      }
    }
    if(state!="ready"||!engine_ready||paused||quit){bool requested=wake&&!paused&&!quit&&state!="gaming_blocked"&&state!="manually_paused"&&state!="stopping"&&!snapshot.value("circuit_open",false);if(requested)demand=true;++rejections;auto code=light_manager::state_code(paused?"manually_paused":quit?"stopping":state);if(requested&&state=="unloaded")code="engine_loading";error(res,code);return {};}
    const unsigned connection_limit = loaded_inkling ? (wake ? 384 : 392) : ((!wake && service_kind=="light") ? 14 : 12);
    const bool queued=config.value("cpu_decision_queue",false);
    if(connections+object3d_waiters>=(queued ? 32u : connection_limit)){
      ++rejections;error(res,queued?"decision_queue_full":"manager_busy",queued?429:503);return {};
    }
    ++connections;if(wake)++active;if(route)model_admitted=true;return std::make_shared<lease>(this,wake,epoch.load(),generation.load());
  }
  void proxy(const httplib::Request &req,httplib::Response &res,const httplib::ContentReader *reader=nullptr,
             int peer_port=0,const std::string &peer_path={}){
    std::string d1_payload;const bool d1_request=service_kind=="d1"&&(req.path=="/v1/decide"||req.path=="/internal/d1/overflow")&&reader;
    if(d1_request){
      bool oversized=false;const bool read_ok=(*reader)([&](const char*data,size_t n){if(d1_payload.size()+n>16ull*1024*1024){oversized=true;return false;}d1_payload.append(data,n);return true;});
      if(!read_ok){error(res,oversized?"invalid_or_oversized_upload":"invalid_request",oversized?413:400);return;}
      auto payload=json::parse(d1_payload,nullptr,false);const auto issue=payload.is_discarded()?std::string("Request body is not valid JSON."):d1_schema_error(payload);
      if(!issue.empty()){res.status=400;auto body=json({{"error",{{"code","invalid_request"},{"message",issue}}}});body["guidance"]=guidance_for("invalid_request",400);res.set_content(body.dump(),"application/json");return;}
    }
    // A delete-on-close spool supports both chunked and fixed-length uploads
    // without buffering multi-image JSON bodies in the manager's RAM.
    HANDLE file=INVALID_HANDLE_VALUE;uint64_t length=0;bool valid=true;
    struct file_guard {HANDLE &h;~file_guard(){if(h!=INVALID_HANDLE_VALUE)CloseHandle(h);}} guard{file};
    if(reader&&!d1_request){
      wchar_t temp[MAX_PATH];if(!GetTempFileNameW(logs.c_str(),L"lmr",0,temp)){error(res,"upload_storage_unavailable");return;}
      file=CreateFileW(temp,GENERIC_READ|GENERIC_WRITE,0,nullptr,CREATE_ALWAYS,FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE|FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
      if(file==INVALID_HANDLE_VALUE){DeleteFileW(temp);error(res,"upload_storage_unavailable");return;}
      auto receive=[&](const char *data,size_t n){length+=n;if(length>(peer_port?64ull:512ull)*1024*1024||quit||(!peer_port&&paused))return false;DWORD wrote=0;return WriteFile(file,data,(DWORD)n,&wrote,nullptr)&&wrote==n;};
      valid=peer_port?reader->read_raw(receive):(*reader)(receive);
      if(!valid){const bool cancelled=quit||(!peer_port&&paused);error(res,cancelled?"request_cancelled":"invalid_or_oversized_upload",cancelled?503:400);return;}
    } else if(d1_request) length=d1_payload.size();
    std::optional<bool> route;
    if(config.contains("inkling_engine") && (req.path=="/v1/chat/completions" || req.path=="/v1/generate" || req.path=="/v1/score")) {
      const auto model=read_model_name(file,length);
      if(model==light_model_name::invalid){error(res,"invalid_request",400);return;}
      if(model==light_model_name::unknown || (req.path=="/v1/score" && model==light_model_name::qwen)){error(res,"model_not_found",404);return;}
      route=model==light_model_name::inkling || model==light_model_name::omitted;
    }
    std::shared_ptr<lease> hold;
    if(!peer_port){hold=admit(req,res,req.method=="POST"&&req.path!="/manager/dflash",route);if(!hold)return;}
    const auto request_epoch=hold?hold->epoch:0;auto u=std::make_shared<upstream>();u->disconnected=req.is_connection_closed;
    u->worker_request=!peer_port;
    auto interrupted=[this,peer_port,request_epoch]{return quit||(!peer_port&&(request_epoch!=epoch||paused));};
    std::string target=req.path=="/manager/dflash"?"/control/dflash":req.target;bool request_route=req.path.rfind("/v1/requests/",0)==0;
    if(request_route){auto id_text=req.path.substr(13);uint64_t id=0;auto parsed=std::from_chars(id_text.data(),id_text.data()+id_text.size(),id);if(parsed.ec!=std::errc()||parsed.ptr!=id_text.data()+id_text.size()||(id>>32)!=hold->generation||!(id&0xffffffffu)){error(res,"request_not_found",404);return;}target="/v1/requests/"+std::to_string(id&0xffffffffu);}
    if(req.path=="/internal/d1/overflow") target="/v1/decide";
    if(!u->open(peer_port?peer_port:upstream_port,req.method,peer_port?peer_path:target,peer_port?1260000:0)){error(res,"upstream_unavailable");return;}
    {std::lock_guard<std::mutex> l(requests_mutex);requests.erase(std::remove_if(requests.begin(),requests.end(),[](auto&w){return w.expired();}),requests.end());requests.push_back(u);}
    if(interrupted()){u->cancel();error(res,"request_cancelled");return;}
    std::wstring headers=L"Content-Type: "+wide(req.get_header_value("Content-Type","application/json"))+L"\r\n";
    for(const auto& key:{"Accept","Authorization","X-Request-ID"})if(req.has_header(key))headers+=wide(key)+L": "+wide(req.get_header_value(key))+L"\r\n";
    if(!u->send(headers,(DWORD)length)){error(res,"upstream_unavailable");return;}
    if(file!=INVALID_HANDLE_VALUE){SetFilePointer(file,0,nullptr,FILE_BEGIN);char b[65536];DWORD n=0,wrote=0;while(ReadFile(file,b,sizeof(b),&n,nullptr)&&n){auto h=u->request.load();if(!h||interrupted()||!WinHttpWriteData(h,b,n,&wrote)||wrote!=n){error(res,"request_cancelled");return;}}CloseHandle(file);file=INVALID_HANDLE_VALUE;}
    else if(d1_request&&length){DWORD wrote=0;auto h=u->request.load();if(!h||interrupted()||!WinHttpWriteData(h,d1_payload.data(),(DWORD)length,&wrote)||wrote!=length){error(res,"request_cancelled");return;}}
    if(!u->receive()){error(res,interrupted()?"request_cancelled":"upstream_unavailable");return;}
    res.status=(int)u->status();if(hold)hold->accepted=res.status<400;auto type=u->header(WINHTTP_QUERY_CONTENT_TYPE);if(type.empty())type="application/json";
    if(peer_port) for(const auto &[header,label]: {std::pair{WINHTTP_QUERY_LOCATION,"Location"},
                                                std::pair{WINHTTP_QUERY_CONTENT_DISPOSITION,"Content-Disposition"},
                                                std::pair{WINHTTP_QUERY_RETRY_AFTER,"Retry-After"}}) {
      auto value=u->header(header);if(!value.empty())res.set_header(label,value);
    }
    // Error bodies are small and bounded. Preserve engine details and add the
    // same recovery contract used by manager errors, before streaming headers.
    if(res.status>=400){
      std::string raw;char b[8192];DWORD n=0;bool complete=false;
      while(raw.size()<65536){auto h=u->request.load();if(!h||!WinHttpReadData(h,b,sizeof(b),&n))break;if(!n){complete=true;break;}raw.append(b,n);}
      u->cancel();auto body=json::parse(raw,nullptr,false);
      if(!complete||!body.is_object())body={{"error",{{"code","upstream_error"},{"message","The engine returned an unreadable or oversized error response."}}},{"upstream_detail",raw.substr(0,5120)}};
      if(!peer_port){explain_body(body,res.status);if(body["guidance"]["retryable"]==true)res.set_header("Retry-After","5");}
      res.set_content(body.dump(-1,' ',false,json::error_handler_t::replace),"application/json");return;
    }
    const bool sse=!peer_port&&type.find("text/event-stream")!=std::string::npos;
    auto stream_help=sse?std::make_shared<light_manager::stream_guidance>():nullptr;
    const bool request_list = req.path == "/v1/requests";
    auto rewrite = (hold && !sse && (request_route || request_list || req.path == "/v1/generate"))
        ? std::make_shared<light_manager::request_id_rewriter>(hold->generation, request_list) : nullptr;
    res.set_header("Cache-Control","no-store");auto after=u->header(WINHTTP_QUERY_RETRY_AFTER);if(!peer_port&&!after.empty())res.set_header("Retry-After",after);
    res.set_chunked_content_provider(type,[this,u,hold,interrupted,sse,rewrite,stream_help](size_t,httplib::DataSink &sink){
      if(interrupted()||u->aborted){if(sse){json body={{"error",{{"code","request_cancelled"}}}};explain_body(body,503);const std::string event="event: error\ndata: "+body.dump()+"\n\n";sink.write(event.data(),event.size());}sink.done();return false;}
      char b[16384];DWORD n=0;auto h=u->request.load();if(!h||!WinHttpReadData(h,b,sizeof(b),&n))return false;
      try{if(rewrite||stream_help){auto changed=rewrite?rewrite->feed(std::string_view(b,n),n==0):stream_help->feed(std::string_view(b,n),n==0);if(!changed.empty()&&!sink.write(changed.data(),changed.size())){u->cancel();return false;}}else if(n&&!sink.write(b,n)){u->cancel();return false;}}
      catch(const std::exception&){log.emit("upstream_response_transform_failed");if(sse){json body={{"error",{{"code","invalid_upstream_stream"}}}};explain_body(body,502);auto event="event: error\ndata: "+body.dump()+"\n\n";sink.write(event.data(),event.size());}u->cancel();return false;}
      if(!n)sink.done();return true;
    },[u,hold](bool){u->cancel();});
  }
  void serve_health(httplib::Response &res){std::lock_guard<std::mutex> l(mutex);auto s=status_locked();bool ready=s["state"]=="ready"&&engine_ready&&!paused&&!memory_blocked&&!adapter_pressure&&!object3d_handoff&&!host_draining;res.status=ready?200:503;res.set_header("Cache-Control","no-store");auto h=engine_health.is_object()?engine_health:json::object();h["status"]=ready?"ok":"unavailable";h["ready"]=ready;h["manager"]=s;if(!ready){auto code=host_draining?std::string("host_memory_drain"):(memory_blocked||adapter_pressure)?std::string(memory_block_code()):object3d_handoff?"object3d_handoff":light_manager::state_code(paused?"manually_paused":s.value("state","unloaded"));h["error"]={{"code",code},{"message",code}};explain_body(h,503);if(h["guidance"]["retryable"]==true)res.set_header("Retry-After","5");}res.set_content(h.dump(),"application/json");}
  void serve_metrics(httplib::Response &res){
      std::lock_guard<std::mutex> lock(mutex);
      auto m=last_metrics.is_object()?last_metrics:json::object();
      const auto age=GetTickCount64()-metrics_ms;
      m["manager"]=status_locked();
      m["engine_snapshot_utc"]=metrics_utc;
      m["engine_snapshot_generation"]=metrics_generation;
      m["engine_snapshot_monotonic_ms"]=metrics_ms?json(metrics_ms):json(nullptr);
      m["engine_snapshot_age_ms"]=metrics_ms?json(age):json(nullptr);
      m["engine_snapshot_stale"]=!engine_alive||!engine_ready||snapshot["state"]!="ready"||
                                 metrics_generation!=generation||!metrics_ms||age>3000;
      res.set_header("Cache-Control","no-store");
      res.set_content(m.dump(),"application/json");
    }
  manager &decision_service() { return cpu ? *cpu : *this; }
  void request_retry() { if(cpu) cpu->retry=true; retry=true; }
  void setup_peer_routes() {
    if(decision_port) {
      http.Get("/health/decide",[this](const auto&r,auto&s){proxy(r,s,nullptr,decision_port,"/health");});
      http.Get("/manager/status/decide",[this](const auto&r,auto&s){proxy(r,s,nullptr,decision_port,"/manager/status");});
    }
    if(!vision_port)return;
    http.Get("/health/vision",[this](const auto&r,auto&s){proxy(r,s,nullptr,vision_port,"/health");});
    http.Get("/manager/status/vision",[this](const auto&r,auto&s){proxy(r,s,nullptr,vision_port,"/manager/status");});
    http.Get(R"(/v1/objects/[a-f0-9]{32}(/(object\.ply|transform\.json))?)",
             [this](const auto&r,auto&s){proxy(r,s,nullptr,vision_port,r.path);});
    for(auto path:{"/v1/objects","/internal/sam2/segment"})
      http.Post(path,[this](const auto&r,auto&s,const httplib::ContentReader&reader){
        if(r.path=="/internal/sam2/segment"&&r.remote_addr!="127.0.0.1"&&r.remote_addr!="::1"){
          error(s,"local_control_only",403);return;
        }
        proxy(r,s,&reader,vision_port,r.path);
      });
  }
  void setup_routes(){
    http.set_post_routing_handler([this](const auto&,auto&res){res.set_header("Link","</docs>; rel=\"help\", </manager/status>; rel=\"status\"");const char* header=service_kind=="d1"?"X-d1-Next-Action":"X-Light-Next-Action";res.set_header(header,"On failure, read JSON guidance or GET /docs and GET /manager/status. A cancelled request is incomplete; do not accept a partial result.");res.set_header("Cache-Control","no-store");});
    http.set_error_handler([this](const auto&,auto&res){auto body=json::parse(res.body,nullptr,false);if(!body.is_object())body={{"error",{{"code","http_"+std::to_string(res.status)},{"message","The HTTP request was not successful. Check its method, path, headers and body."}}}};if(!body.contains("guidance"))explain_body(body,res.status);res.set_content(body.dump(-1,' ',false,json::error_handler_t::replace),"application/json");});
    http.set_exception_handler([this](const auto&,auto&res,std::exception_ptr){error(res,"manager_internal_error",500);});
    setup_peer_routes();
    if(config.contains("docs_directory")) {
      http.Get("/docs/(API|ARCHITECTURE|BUILD|DECISIONS|PERFORMANCE|SERVER|VISION)(\\.md)?",[this](const auto&r,auto&s){
        const auto directory=fs::u8path(config.at("docs_directory").get<std::string>());
        std::ifstream file(directory/(r.matches[1].str()+".md"),std::ios::binary);
        if(!file){error(s,"route_not_found",404);return;}
        s.set_content(std::string(std::istreambuf_iterator<char>(file),{}),"text/plain; charset=utf-8");
      });
    }
    for(auto path:{"/","/docs"})http.Get(path,[this](const auto&,auto&res){std::string doc=docs_text.empty()?light_manager::usage:docs_text;if(config.contains("inkling_engine")){const std::string discovery="Configure this model explicitly; GET /v1/models is not implemented.";auto at=doc.find(discovery);if(at!=std::string::npos)doc.replace(at,discovery.size(),"GET /v1/models lists configured models. The example below selects Qwen.");doc+="\nPOST /v1/score scores Inkling text. Supply text and optional prefix. Token records contain UTF-8 byte offsets and the observed probability.\nModels: GET /v1/models. Select Inkling-2-Mini (alias inkling-mini) or Qwen3.8-27B in the model field. A model switch drains current work. Retry 503 engine_loading. Omitting the model selects Inkling. Its 32 inference lanes share a startup-sized context pool. GET /health reports its current size. Set reasoning_effort to none for a direct answer. With tools enabled, none permits text answers and function calls while blocking the thinking channel. Numeric zero selects the trained effort level. Short bounded requests can use up to 384 lanes when prompt plus output allowance fits 128 tokens.\n";}if(config.contains("inkling_projector")) doc+="\nInkling image input: POST /v1/chat/completions with user or tool content parts of type image_url. Use image_url.url containing a PNG or JPEG Base64 data URL. Attach up to four images in order. Streaming, function calls and reasoning_effort none work with images. GET /health reports vision_enabled and vision_artifact.\n";res.set_content(doc,"text/plain; charset=utf-8");});
    http.Get("/v1/models",[this](const auto&,auto&res){if(!config.contains("inkling_engine")){error(res,"model_listing_unavailable",404);return;}
      json data=json::array();
      for(const char *name:{"Qwen3.8-27B","Inkling-2-Mini"}) data.push_back({{"id",name},{"object","model"},{"created",0},{"owned_by","local"}});
      res.set_content(json({{"object","list"},{"data",data}}).dump(),"application/json");});
    http.Get("/manager/status",[this](auto&,auto&res){auto current=status(); if(cpu) current["cpu"]=cpu->status();
      current["gpu_policy"]=gpu_policy;
      res.set_content(current.dump(),"application/json");});
    http.Get("/manager/memory",[this](const auto&req,auto&res){
      if(service_kind=="d1") {
        if(req.remote_addr!="127.0.0.1"&&req.remote_addr!="::1"){error(res,"local_control_only",403);return;}
        res.set_content(memory_status().dump(),"application/json");return;
      }
      memory_control(req,res);
    });
    http.Post("/manager/memory",[this](const auto&req,auto&res){memory_control(req,res);});
    http.Get("/health",[this](auto&,auto&res){decision_service().serve_health(res);});
    http.Get("/metrics",[this](auto&,auto&res){decision_service().serve_metrics(res);});
    http.Get("/manager/dflash",[this](const auto&req,auto&res){
      if(service_kind!="light"){error(res,"not_found",404);return;}
      if(req.remote_addr!="127.0.0.1"&&req.remote_addr!="::1"){error(res,"local_control_only",403);return;}
      proxy(req,res);
    });
    http.Post("/manager/dflash",[this](const auto&req,auto&res,const httplib::ContentReader&reader){
      if(service_kind!="light"){error(res,"not_found",404);return;}
      if(req.remote_addr!="127.0.0.1"&&req.remote_addr!="::1"){error(res,"local_control_only",403);return;}
      proxy(req,res,&reader);
    });
    http.Post("/shutdown",[this](const auto&req,auto&res){if(req.remote_addr!="127.0.0.1"&&req.remote_addr!="::1"){error(res,"local_control_only",403);return;}quit=true;abort_requests();res.set_content("{\"status\":\"shutting_down\"}","application/json");});
    http.Post("/manager/(pause|resume|retry)",[this](const auto&req,auto&res){if(req.remote_addr!="127.0.0.1"&&req.remote_addr!="::1"){error(res,"local_control_only",403);return;}auto op=req.matches[1].str();if(op=="retry")request_retry();else pause(op=="pause");res.set_content(status().dump(),"application/json");});
    for(auto path:{"/v1/chat/completions","/v1/generate","/v1/decide"})http.Post(path,[this](const auto&r,auto&s,const httplib::ContentReader&reader){
      if(cpu && r.path!="/v1/decide"){error(s,"route_not_found",404);return;}
      if(decision_port&&r.path=="/v1/decide"){proxy(r,s,&reader,decision_port,r.path);return;}
      decision_service().proxy(r,s,&reader);
    });
    if(cpu) http.Post("/internal/d1/overflow",[this](const auto&r,auto&s,const httplib::ContentReader&reader){
      if(r.remote_addr!="127.0.0.1" && r.remote_addr!="::1"){error(s,"local_control_only",403);return;}
      // Only the CPU queue can start the GPU. An overflow request needs an already ready worker.
      if(!engine_ready || paused || quit || object3d_handoff || memory_blocked || adapter_pressure || overflow_host_blocked){error(s,"engine_unavailable");return;}
      proxy(r,s,&reader);
    });
    if (service_kind == "light") {
      if(config.contains("inkling_engine")) http.Post("/v1/score",[this](const auto&r,auto&s,const httplib::ContentReader&reader){proxy(r,s,&reader);});
      http.Get("/v1/requests", [this](const auto &r, auto &s) { proxy(r, s); });
      http.Patch("/v1/requests/[0-9]+", [this](const auto &r, auto &s, const httplib::ContentReader &reader) {
        proxy(r, s, &reader);
      });
    }
    http.Get("/v1/requests/[0-9]+",[this](const auto&r,auto&s){proxy(r,s);});
    http.Delete("/v1/requests/[0-9]+",[this](const auto&r,auto&s){proxy(r,s);});
  }
  bool start_engine(){
    if(!detector.scan().empty()||!detector.stats().snapshot_ok||paused||quit)return false;
    std::vector<std::wstring> args;
    if(!GetEnvironmentVariableW(L"LIGHT_DELTA_GROUP_RUNS",nullptr,0))
      SetEnvironmentVariableW(L"LIGHT_DELTA_GROUP_RUNS",L"1");
    if(config.contains("engine_arguments")&&config["engine_arguments"].is_array()){
      for(auto&a:config["engine_arguments"])args.push_back(wide(a.get<std::string>()));
      if(config.contains("runtime")&&!config.value("runtime",std::string()).empty())SetEnvironmentVariableW(L"ROCM_PATH",wide(config.at("runtime")).c_str());
      if(config.contains("runtime_bin")&&!config.value("runtime_bin",std::string()).empty()){
        std::wstring path;
        if(config.contains("runtime")&&!config.value("runtime",std::string()).empty())path=wide(config.at("runtime"))+L"\\bin;";
        path+=wide(config.at("runtime_bin"))+L";"+original_path;SetEnvironmentVariableW(L"PATH",path.c_str());
      }
    } else {
      args={L"-m",wide(config.at("model")),L"--mmproj",wide(config.at("projector")),L"--host",L"127.0.0.1",L"--port",std::to_wstring(upstream_port),L"--telemetry-dir",(logs/L"telemetry").wstring(),L"--telemetry-queue",L"16384",L"--telemetry-rotate-mb",L"256",L"--telemetry-retention-files",L"24",L"--telemetry-flush-ms",L"250",L"--telemetry-compress",L"--telemetry-diagnostic"};
      SetEnvironmentVariableW(L"ROCM_PATH",wide(config.at("runtime")).c_str());
      std::wstring path=wide(config.at("runtime"))+L"\\bin;"+wide(config.at("runtime_bin"))+L";"+original_path;SetEnvironmentVariableW(L"PATH",path.c_str());
    }
    if (service_kind=="light" && !memory_path.empty()) {
      auto override_arg=[&](const std::wstring & key, uint64_t value) {
        for(size_t i=0;i<args.size();++i)if(args[i]==key){args.erase(args.begin()+i,args.begin()+std::min(i+2,args.size()));--i;}
        args.push_back(key);args.push_back(std::to_wstring(value));
      };
      json policy;{std::lock_guard<std::mutex> lock(mutex);policy=memory_applied;}
      override_arg(L"--max-context",policy.at("max_context_tokens"));
      override_arg(L"--kv-min-tokens",policy.at("min_context_tokens"));
      const bool shared=policy["profile"]=="shared" && wanted_shared;
      shared_allocation=shared;
      const uint64_t ceiling=std::min(pressure_context_ceiling.load(),shared?config.value("shared_context_ceiling_tokens",uint64_t(8192)):200704);
      const uint64_t candidate=std::min(ceiling,policy.at("max_context_tokens").get<uint64_t>());
      const uint64_t pool=shared?std::max(policy.at("min_context_tokens").get<uint64_t>(),candidate/256*256):candidate;
      override_arg(L"--kv-max-tokens",pool);
      if(shared)override_arg(L"--kv-initial-tokens",pool);
      const uint64_t reserve=shared?policy.at("d1_reserve_mib").get<uint64_t>():0;
      auto peer=small_request(config.value("memory_peer_port",8091),"GET","/manager/memory");
      // The qualified shared ceiling bounds residency even if the peer exits
      // during load. Do not count its already-resident model twice.
      const bool peer_resident=peer.is_object()&&peer.value("engine_ready",false);
      override_arg(L"--kv-headroom-mib",policy.at("headroom_mib"));
      // The shared reservation includes the usual 512 MiB startup
      // scratch margin; adding it again can prevent even a small pool loading.
      override_arg(L"--kv-reserve-mib",shared&&!peer_resident?reserve:config.value("kv_startup_reserve_mib",uint64_t(512)));
      // Fixed benchmark capacity disables memory protection; never allow it
      // in a coordinated production service.
      for(size_t i=0;i<args.size();++i)if(args[i]==L"--kv-fixed-tokens"){args.erase(args.begin()+i,args.begin()+std::min(i+2,args.size()));--i;}
    }
    const auto engine_key=loaded_inkling?"inkling_engine":"engine";
    if(loaded_inkling) {
      const auto runtime=config.at("inkling_runtime_bin").get<std::string>();
      SetEnvironmentVariableW(L"PATH",(wide(runtime)+L";"+original_path).c_str());
      // The per-request ceiling and aggregate physical pool are independent.
      // The child fits the actual f16 global KV, SWA rings, recurrent state and
      // attention workspace on the R9700 under the manager's residency policy.
      uint64_t pool = 1048576, per_request = 1048576, headroom = 1024;
      if (!memory_path.empty()) {
        std::lock_guard<std::mutex> lock(mutex);
        per_request = memory_applied.at("max_context_tokens").get<uint64_t>();
        headroom = memory_applied.at("headroom_mib").get<uint64_t>();
        if (pressure_context_ceiling.load() < 200704) pool = pressure_context_ceiling.load();
        if (shared_allocation) {
          pool = std::min(pool, inkling_pool_tokens);
          headroom += inkling_peer_headroom_mib;
        }
      }
      // The shared policy's maximum is the Qwen context ceiling. An explicit
      // model limit can extend it for Inkling. A lower operator cap still binds.
      const auto model_limit=config.value("inkling_request_ceiling_tokens",per_request);
      per_request=memory_path.empty() || per_request==200704 ? model_limit : std::min(per_request,model_limit);
      if (pool < 2048) return false;
      args = {L"-m",wide(config.at("inkling_model")),L"--host",L"127.0.0.1",L"--port",std::to_wstring(upstream_port),
              L"--shared-kv",L"--parallel",L"32",L"--kv-fixed-tokens",std::to_wstring(pool/2048*2048),
              L"--arena-headroom-mib",std::to_wstring(headroom),L"--request-ceiling",std::to_wstring(per_request),
              L"--telemetry-dir",(logs/"inkling-telemetry").wstring()};
      if (config.contains("inkling_projector")) {
        args.push_back(L"--mmproj");
        args.push_back(wide(config.at("inkling_projector")));
      }
    }
    if (!gpu_policy.is_null() && config.value("cpu_decision_queue",false)) {
      args.push_back(L"--gpu-queue-threshold-ms");
      args.push_back(std::to_wstring(gpu_policy_ms("decision_gpu_queue_ms",5000)));
    }
    auto stamp=std::to_string(GetTickCount64());auto output=logs/("managed-engine-"+stamp+".log");
    // Keep console archives bounded independently of engine telemetry. Only
    // manager-owned, inactive console files in this exact log directory qualify.
    std::vector<fs::path> archives;std::error_code ec;
    for(fs::directory_iterator it(logs,ec),end;!ec&&it!=end;it.increment(ec)){auto name=it->path().filename().string();if(it->is_regular_file(ec)&&name.rfind("managed-engine-",0)==0&&(it->path().extension()==".log"||it->path().extension()==".previous"))archives.push_back(it->path());}
    std::sort(archives.begin(),archives.end(),[](const auto&a,const auto&b){return fs::last_write_time(a)>fs::last_write_time(b);});
    for(size_t i=30;i<archives.size();++i)fs::remove(archives[i],ec);
    bool ok=child.spawn(fs::path(wide(config.at(engine_key))),args,root,output);
    const auto host_limit=loaded_inkling && shared_allocation ? config.value("shared_host_working_set_mib",uint64_t(0)) : 0;
    if(ok && host_limit) {
      SIZE_T low=0,high=0;
      DWORD flags=0;
      // Limit pageable host residency before this worker can accept requests.
      ok=GetProcessWorkingSetSizeEx(child.process,&low,&high,&flags) &&
         SetProcessWorkingSetSizeEx(child.process,low,host_limit*1048576,QUOTA_LIMITS_HARDWS_MAX_ENABLE);
      const DWORD error=ok?0:GetLastError();
      log.emit("inkling_host_working_set_limit",{{"success",ok},{"error",error},{"limit_mib",host_limit}});
      if(!ok) {child.close();SetLastError(error);}
    }
    launch_ms=GetTickCount64();
    if(ok){apply_priority(child.process,child_priority);const std::string prefix=service_kind=="d1"?"d1_worker":"light_server";std::ofstream(logs/(prefix+std::string(".pid")))<<child.pid;std::ofstream(logs/(prefix+std::string(".stderr.path")))<<output.string();std::ofstream(logs/(prefix+std::string(".stdout.path")))<<output.string();}
    log.emit(ok?"engine_started":"engine_start_failed",{{"pid",child.pid},{"generation",generation.load()},{"error",ok?0:GetLastError()},{"log",output.string()},{"engine",config.value(engine_key,"")},{"upstream_port",upstream_port},{"child_priority",child_priority}});
    return ok;
  }
  void run_controller();
};
void manager::refresh_config(uint64_t now){
  if(!config_watch.due(now))return;
  std::lock_guard<std::mutex> lock(mutex);
  config_reload["last_check_ms"]=now;
  try {
    light_manager::lifecycle_config timers;
    config_reload["error"]="";
    if(config_watch.poll(now,timers)) {
      timers=light_manager::apply_gpu_timers(timers,gpu_policy,service_kind=="light");
      controller.reconfigure(timers);
      config_reload["idle_ms"]=timers.idle_ms;
      config_reload["last_reload_ms"]=now;
      config_reload["restart_required_fields"]=config_watch.restart_fields();
      log.emit("config_reloaded",config_reload);
    }
    config_reload["error"]="";
  } catch(const std::exception &error) {
    config_reload["error"]=error.what();
    log.emit("config_reload_failed",{{"error",error.what()}});
  }
}
void manager::run_controller(){
  if(cpu) cpu->worker=std::thread([this]{cpu->run_controller();});
  sampler=std::thread([this]{
    const bool light=service_kind=="light";
    uint64_t last_metrics_poll=0,last_health_poll=0,poll_generation=0;
    light_metrics_rates rates;
    while(!quit){
      if(engine_alive){
        const auto gen=generation.load();
        auto now=GetTickCount64();
        if(gen!=poll_generation || now-last_health_poll>=1000){
          last_health_poll=now;
          auto h=small_request(upstream_port,"GET","/health");
          const bool ready=h.is_object()&&h.value("ready",false);
          std::lock_guard<std::mutex> lock(mutex);
          if(gen==generation&&engine_alive){
            if(ready && !model_ready_since) model_ready_since=GetTickCount64();
            engine_ready=ready;
            engine_health=std::move(h);
          }
        }
        now=GetTickCount64();
        if(gen!=poll_generation || now-last_metrics_poll>=(light?250u:1000u)){
          last_metrics_poll=now;
          poll_generation=gen;
          auto m=small_request(upstream_port,"GET","/metrics");
          std::lock_guard<std::mutex> lock(mutex);
          if(gen==generation&&engine_alive&&m.is_object()&&!m.contains("error")&&
             (!light||m.contains("admitted"))){
            const auto now=GetTickCount64();
            if(m.contains("generated_tokens")&&m.contains("kv_total_tokens")&&m.contains("kv_free_tokens")){
              m["occupied_lanes"]=m["admitted"];
              m["kv_used_tokens"]=m.at("kv_total_tokens").get<uint64_t>()-m.at("kv_free_tokens").get<uint64_t>();
              if(!m.contains("request_concurrency")&&m.contains("dflash")&&m["dflash"].contains("request_concurrency"))
                m["request_concurrency"]=m["dflash"].at("request_concurrency");
              if(m.contains("request_concurrency"))
                m["available_lanes"]=std::max(0,m.value("request_concurrency",0)-m.value("admitted",0));
            }
            if(light) rates.update(m,now,gen,loaded_inkling);
            backend_active=m.value("admitted",0u)+m.value("queue_depth",0u);
            last_metrics=std::move(m);metrics_utc=utc();metrics_generation=gen;metrics_ms=now;
          }
        }
      }
      Sleep(light?50:100);
    }
  });
  std::string previous;json games=json::array();uint64_t last_scan=0;bool game_running=false,start_failed=false;
  while(!quit){
    refresh_config(GetTickCount64());
    {std::lock_guard<std::mutex> l(requests_mutex);for(auto&w:requests)if(auto u=w.lock())if(u->disconnected&&u->disconnected())u->cancel();}
    auto now=GetTickCount64();if(!last_scan||now-last_scan>=1000){last_scan=now;auto found=detector.scan();games=json::array();for(auto&g:found)games.push_back({{"name",narrow(g.name)},{"app_id",g.app_id},{"process_count",g.processes.size()}});game_running=!found.empty()||!detector.stats().snapshot_ok;if(!detector.stats().snapshot_ok)games.push_back({{"name","Process detection unavailable"},{"app_id",0}});}
    bool running=child.running();{std::lock_guard<std::mutex> l(mutex);engine_alive=running;}
    if(!memory_path.empty()) sample_host_memory(running);
    if (!memory_path.empty() && now-memory_poll_ms>=1000) {
      memory_poll_ms=now;refresh_memory(running);
      if(!config.value("test_mode",false) || config.value("memory_real_gpu",false)) {
        adapter_memory.sample();
        std::lock_guard<std::mutex> lock(mutex);
        const uint64_t headroom=memory_valid?memory_requested.at("headroom_mib").get<uint64_t>()*1048576:UINT64_MAX;
        const bool pressure=!adapter_memory.valid || adapter_memory.free_bytes()<headroom;
        // Inkling measures and refits its own arena before reporting ready.
        // Its temporary warmup allocations do not set the next launch ceiling.
        const bool inkling_warming=running && loaded_inkling && !model_ready_since;
        const bool enforce_pressure=pressure && (!inkling_warming || !adapter_memory.valid);
        if(enforce_pressure && !adapter_pressure && running) {
          memory_reload=true;
          if(service_kind=="light") {
            const uint64_t configured=memory_valid&&shared_allocation.load()?
              config.value("shared_context_ceiling_tokens",uint64_t(8192)):200704;
            const uint64_t capacity=engine_ready&&engine_health.is_object()?engine_health.value("shared_kv_backing_rows",engine_health.value("kv_capacity_tokens",configured)):
              std::min(pressure_context_ceiling.load(),configured);
            pressure_context_ceiling=std::max(memory_valid?memory_requested.value("min_context_tokens",uint64_t(2048)):uint64_t(2048),capacity/512*256);
          }
          log.emit("adapter_memory_pressure",{{"valid",adapter_memory.valid},{"used_bytes",adapter_memory.used},{"total_bytes",adapter_memory.total}});
        }
        adapter_pressure=enforce_pressure;
        adapter_snapshot={{"valid",adapter_memory.valid},{"used_bytes",adapter_memory.used},
          {"total_bytes",adapter_memory.total},{"headroom_bytes",headroom},{"pressure",pressure},
          {"query_status",adapter_memory.status},{"instances",narrow(adapter_memory.observed_names)}};
      }
    }
    if(object3d_turn) {
      const bool reserved=mutex_held(object3d_turn) || (object3d_handoff && mutex_held(object3d_residency));
      if(reserved!=object3d_handoff) {
        std::lock_guard<std::mutex> lock(mutex);
        object3d_handoff=reserved;
        memory_quiet_ms=0;
      }
    }
    if (startup_owned && (!running || engine_ready)) release_startup_gate();
    if(child.process&&!running){start_failed=true;DWORD code=0;GetExitCodeProcess(child.process,&code);{std::lock_guard<std::mutex> l(mutex);last_exit_code=code;last_stop_completed_ms=now;}log.emit("engine_exited",{{"pid",child.pid},{"exit_code",code},{"generation",generation.load()},{"shutdown_ms",stop_ms?now-stop_ms:0},{"stop_reason",last_stop_reason},{"engine",config.value(loaded_inkling?"inkling_engine":"engine","")}});if(code==75&&!paused&&!quit&&!game_running){demand=true;log.emit("controlled_restart_requeued",{{"reason","engine_requested_restart"},{"backoff_ms",5000u}});}child.close();diagnostics.close();engine_ready=false;backend_active=0;stop_ms=0;}
    light_manager::lifecycle_input in;in.now_ms=now;in.demand=demand.exchange(false);in.active_requests=active;in.process_running=running;in.process_ready=engine_ready;in.game_running=game_running;in.manually_paused=paused;in.retry=retry.exchange(false);in.start_failed=start_failed;start_failed=false;
    const bool urgent_host_release=host_draining && running &&
      host_available/1048576<config.value("shared_host_abort_mib",uint64_t(0));
    if(urgent_host_release) in.manually_paused=true;
    if(!running && requested_inkling!=loaded_inkling) in.demand=true;
    bool overflow=true;
    if(cpu) {
      auto queue=cpu->engine_ready ? small_request(cpu->upstream_port,"GET","/gpu-demand") : json(nullptr);
      overflow=queue.is_object() && queue.value("needed",false);
      in.demand=overflow && !running;
      in.retain_pending_demand=false;
      if(in.retry) controller.reset_failures();
      in.retry=false;
      load_requested=false;
    }
    if(in.demand || in.retry)load_requested=true;
    if(running || paused || game_running || memory_disabled || overflow_host_blocked)load_requested=false;
    if (!memory_path.empty()) {
      in.memory_blocked=memory_blocked || adapter_pressure || object3d_handoff || host_draining ||
        (overflow_host_blocked && (overflow || running));
      if(service_kind=="light" && memory_valid && !object3d_handoff) {
        auto peer=small_request(config.value("memory_peer_port",8091),"GET","/manager/memory");
        json policy;{std::lock_guard<std::mutex> lock(mutex);policy=memory_applied;}
        // A missing peer cannot authorize a change in residency.
        if(peer.is_object() && peer.value("enabled",false)) {
          decision_worker_present=peer.value("cpu_engine_running",false) || peer.value("engine_running",false);
          const bool shared=policy["profile"]=="shared" &&
            (requested_inkling.load() || peer.value("engine_running",false) || peer.value("load_requested",false));
          if(shared!=wanted_shared) {wanted_shared=shared;pressure_context_ceiling=200704;}
          if(running && wanted_shared!=shared_allocation.load()) {
            memory_blocked=true;in.memory_blocked=true;memory_reload=true;
          }
        }
      }
      if (running && in.memory_blocked) {
        auto work=small_request(upstream_port,"GET","/metrics");
        const unsigned busy=work.is_object()?work.value("admitted",0u)+work.value("queue_depth",0u):1;
        if (active || busy) memory_quiet_ms=0;
        else if (!memory_quiet_ms) memory_quiet_ms=now;
        const auto quiet_ms=object3d_handoff ? gpu_policy_ms("text_drain_quiet_ms",2000) : 2000;
        if (active || busy || (!host_draining && now-memory_quiet_ms<quiet_ms)) in.active_requests+=1;
      }
      if (!running && !in.memory_blocked && overflow) {
        if (memory_reload.exchange(false)) in.demand=true;
        if (in.demand || in.retry) {
          auto peer=small_request(config.value("memory_peer_port",service_kind=="light"?8091:8081),"GET","/manager/memory");
          json applied;{std::lock_guard<std::mutex> lock(mutex);applied=memory_applied;}
          bool peer_ok=peer.is_object()&&peer.value("enabled",false)&&peer.value("applied",json(nullptr))==applied;
          if(service_kind=="light" && wanted_shared && !requested_inkling && !peer.value("engine_ready",false)) peer_ok=false;
          // A decision load first drains an exclusive Light pool. Light waits
          // for d1 readiness before it constructs the smaller shared pool.
          if(service_kind=="d1" && peer.value("engine_running",false) &&
             !peer.value("shared_allocation",false)) peer_ok=false;
          if((!config.value("test_mode",false) || config.value("memory_real_gpu",false)) && peer_ok) {
            uint64_t required_mib=service_kind=="d1"?applied.at("d1_reserve_mib").get<uint64_t>():23552;
            uint64_t peer_margin=0;
            if(service_kind=="light" && wanted_shared && adapter_memory.valid) {
              // The preflight sample precedes model upload and warmup. Leave
              // room for WDDM residency changes before committing a pool that
              // cannot shrink after allocation (32 MiB caused load failures).
              // A 32 KiB shared backing row can serve global history or a sliding window.
              // The measured ROCm model, compute and recurrent buffers total 18171 MiB.
              const bool inkling=requested_inkling.load();
              const uint64_t bytes_per_token=inkling?32768:65536;
              const uint64_t fixed_mib=(inkling?uint64_t(20736):config.value("shared_fixed_memory_mib",uint64_t(22784)))+
                config.value("shared_startup_margin_mib",uint64_t(512));
              if(inkling) {
                const auto reserve=applied.at("d1_reserve_mib").get<uint64_t>();
                uint64_t resident=0;
                if(peer.value("engine_ready",false)&&peer.contains("backend_health")) {
                  const auto &health=peer["backend_health"];
                  if(health.contains("gpu_memory"))resident=health["gpu_memory"].value("allocated_bytes",uint64_t(0))/1048576;
                }
                peer_margin=reserve-std::min(reserve,resident);
                inkling_peer_headroom_mib=peer_margin;
              }
              const uint64_t debit=(fixed_mib+applied.at("headroom_mib").get<uint64_t>()+peer_margin)*1048576;
              const uint64_t free=adapter_memory.free_bytes();
              const uint64_t affordable=(free>debit?(free-debit)/bytes_per_token:0)/256*256;
              const uint64_t wanted=std::min({pressure_context_ceiling.load(),config.value("shared_context_ceiling_tokens",uint64_t(8192)),applied.at("max_context_tokens").get<uint64_t>()});
              const uint64_t pool=inkling?std::min(wanted,affordable)/2048*2048:std::min(wanted,affordable);
              peer_ok=pool>=applied.at("min_context_tokens").get<uint64_t>();
              if(peer_ok) {
                if(inkling)inkling_pool_tokens=pool;
                else if(pool<wanted)pressure_context_ceiling=pool;
                required_mib=fixed_mib+pool*bytes_per_token/1048576;
              }
            }
            uint64_t needed=required_mib+applied.at("headroom_mib").get<uint64_t>();
            needed+=peer_margin;
            peer_ok=peer_ok && adapter_memory.valid && adapter_memory.free_bytes()>=needed*1048576;
          }
          if (service_kind=="light" && applied["profile"]=="completions")
            peer_ok=peer_ok && !peer.value("engine_running",true);
          object3d_gpu_gate gpu_gate;
          DWORD gate=peer_ok&&gpu_gate.try_acquire()?WaitForSingleObject(startup_gate,0):WAIT_TIMEOUT;
          if(gate==WAIT_OBJECT_0 || gate==WAIT_ABANDONED)startup_owned=true;
          else {in.memory_blocked=true;demand=true;in.demand=false;in.retry=false;}
        }
      }
    }
    if(cpu && !overflow && running) in.memory_blocked=true;
    if(requested_inkling!=loaded_inkling){
      if(running){
        in.memory_blocked=true;
        auto work=small_request(upstream_port,"GET","/metrics");
        // A just-accepted asynchronous job can outlive its manager connection.
        if(!work.is_object() || work.value("admitted",0u) || work.value("queue_depth",0u))++in.active_requests;
      }
    }
    light_manager::lifecycle_output out;
    {std::lock_guard<std::mutex> l(mutex);in.active_requests=(std::max)(in.active_requests,active.load())+backend_active+(activity_completed.exchange(false)?1:0);out=controller.update(in);
      if(urgent_host_release && out.state==light_manager::lifecycle_state::stopping) {
        out.action=light_manager::lifecycle_action::force_stop;
        out.reason="host_memory_emergency";
        last_stop_reason=out.reason;
      }
      else if(host_draining && std::string_view(out.reason)=="memory_policy_change") out.reason="host_memory_drain";
      else if(cpu && overflow_host_blocked && (std::string_view(out.reason)=="memory_policy_change" ||
          std::string_view(out.reason)=="memory_policy_draining" || std::string_view(out.reason)=="memory_policy_wait"))
        out.reason="insufficient_host_memory";
      else if(cpu && !overflow && !memory_blocked && !object3d_handoff && !adapter_pressure &&
         std::string_view(out.reason)=="memory_policy_change") out.reason="cpu_queue_drained";
      snapshot={{"state",light_manager::state_name(out.state)},{"reason",out.reason},{"deadline_ms",out.deadline_ms},{"monotonic_ms",now},{"circuit_open",out.circuit_open},{"consecutive_failures",out.consecutive_failures},{"games",games},{"engine_pid",running?child.pid:0},{"engine_ready",engine_ready.load()},{"backend_active_requests",backend_active.load()}};
      snapshot["game_priority_active"]=controller.game_priority_active();}
    if(!object3d_handoff) admission_changed.notify_all();
    std::string transition=std::string(light_manager::state_name(out.state))+":"+out.reason;if(previous!=transition){if(out.consecutive_failures){std::lock_guard<std::mutex> l(mutex);last_error=out.reason;}log.emit("state_changed",status());previous=transition;}
    if(out.action==light_manager::lifecycle_action::start){{std::lock_guard<std::mutex> l(mutex);loaded_inkling=requested_inkling.load();model_admitted=false;model_ready_since=0;engine_health=nullptr;engine_ready=false;engine_alive=false;backend_active=0;if(generation>=1048575)throw std::runtime_error("request generation exhausted");++generation;persist_state();}start_failed=!start_engine();{std::lock_guard<std::mutex> l(mutex);engine_alive=child.running();if(start_failed)last_error="process_launch_failed";}}
    if(out.state==light_manager::lifecycle_state::ready&&running&&!diagnostics.process&&config.contains("diagnostics")&&!config.value("test_mode",false)){
      fs::path dir=logs/"diagnostics";fs::create_directories(dir);
      std::vector<std::wstring> args={(logs/"light_server.pid").wstring(),dir.wstring(),wide(config.at(loaded_inkling?"inkling_engine":"engine")),std::to_wstring(upstream_port)};
      if(!diagnostics.spawn(fs::path(wide(config.at("diagnostics"))),args,root,dir/"managed-monitor.log"))log.emit("diagnostics_start_failed",{{"error",GetLastError()}});
    }
    if(out.action==light_manager::lifecycle_action::stop){
      if(loaded_inkling && std::string_view(out.reason)=="idle_timeout") pressure_context_ceiling=200704;
      stop_ms=now;{std::lock_guard<std::mutex> l(mutex);last_stop_reason=out.reason;last_exit_code=STILL_ACTIVE;}abort_requests();engine_ready=false;log.emit("engine_stop_requested",{{"reason",out.reason},{"active_requests",active.load()},{"backend_active_requests",backend_active.load()},{"generation",generation.load()},{"grace_ms",out.deadline_ms>now?out.deadline_ms-now:0u}});
      if(std::string_view(out.reason)=="host_memory_drain" || std::string_view(out.reason)=="host_memory_emergency") {
        diagnostics.close();child.close();engine_alive=false;backend_active=0;
      } else small_request(upstream_port,"POST","/shutdown");
    }
    if(out.action==light_manager::lifecycle_action::force_stop){if(urgent_host_release)abort_requests();{std::lock_guard<std::mutex> l(mutex);last_force_stop_ms=now;}log.emit("engine_forced_stop",{{"elapsed_ms",now-stop_ms},{"reason",last_stop_reason},{"active_requests",active.load()},{"backend_active_requests",backend_active.load()},{"generation",generation.load()}});diagnostics.close();child.close();engine_alive=engine_ready=false;backend_active=0;}
    Sleep(100);
  }
  if(cpu){cpu->quit=true;cpu->abort_requests();cpu->worker.join();}
  abort_requests();engine_ready=false;
  if(child.running()){small_request(upstream_port,"POST","/shutdown");WaitForSingleObject(child.process,4000);}
  diagnostics.close();child.close();engine_alive=false;sampler.join();release_startup_gate();if(startup_gate)CloseHandle(startup_gate);if(object3d_turn)CloseHandle(object3d_turn);if(object3d_residency)CloseHandle(object3d_residency);
}
static manager *app=nullptr;
static BOOL WINAPI console_stop(DWORD){if(app)app->quit=true;return TRUE;}
static LRESULT CALLBACK window_proc(HWND hwnd,UINT msg,WPARAM wp,LPARAM lp){
  if(msg==WM_APP+1&&(lp==WM_RBUTTONUP||lp==WM_CONTEXTMENU)){
    auto menu=CreatePopupMenu();std::string state=app->status().value("state","unknown");AppendMenuW(menu,MF_STRING|MF_DISABLED,0,wide(app->service_name+": "+state).c_str());
    AppendMenuW(menu,MF_STRING,1,L"Pause service");AppendMenuW(menu,MF_STRING,2,L"Resume automatic mode");AppendMenuW(menu,MF_STRING,3,L"Retry startup");AppendMenuW(menu,MF_STRING,4,L"Open logs");AppendMenuW(menu,MF_STRING,6,L"Usage and recovery instructions");AppendMenuW(menu,MF_STRING,5,L"Quit");
    POINT p;GetCursorPos(&p);SetForegroundWindow(hwnd);int chosen=TrackPopupMenu(menu,TPM_RETURNCMD|TPM_NONOTIFY,p.x,p.y,0,hwnd,nullptr);DestroyMenu(menu);
    if(chosen==1)app->pause(true);if(chosen==2)app->pause(false);if(chosen==3)app->request_retry();if(chosen==4)ShellExecuteW(hwnd,L"open",app->logs.c_str(),nullptr,nullptr,SW_SHOWNORMAL);if(chosen==5)app->quit=true;
    if(chosen==6){auto url=L"http://127.0.0.1:"+std::to_wstring(app->port)+L"/docs";ShellExecuteW(hwnd,L"open",url.c_str(),nullptr,nullptr,SW_SHOWNORMAL);}
    return 0;
  }
  if(msg==WM_TIMER&&app->quit){DestroyWindow(hwnd);return 0;}if(msg==WM_DESTROY){PostQuitMessage(0);return 0;}return DefWindowProcW(hwnd,msg,wp,lp);
}
int wmain(int argc,wchar_t **argv){
  try {
    if(argc==2&&std::wstring(argv[1])==L"--inspect-games"){light_game_detector detector;json games=json::array();for(auto&g:detector.scan())games.push_back({{"name",narrow(g.name)},{"app_id",g.app_id},{"process_count",g.processes.size()}});auto s=detector.stats();std::puts(json({{"games",games},{"catalog_games",s.catalog_games},{"snapshot_ok",s.snapshot_ok},{"inaccessible_processes",s.inaccessible_processes}}).dump().c_str());return 0;}
    if(argc!=3||std::wstring(argv[1])!=L"--config"){std::fprintf(stderr,"usage: light_manager --config FILE\n");return 2;}
    fs::path cfgpath=fs::absolute(argv[2]);std::ifstream f(cfgpath);json cfg;f>>cfg;f.close();
    apply_priority(GetCurrentProcess(),cfg.value("manager_priority",std::string("normal")));
    const auto kind=cfg.value("service_kind",std::string("light"));auto mutex_name=wide("Local\\"+(kind=="d1"?std::string("d1Manager-"):std::string("LightManager-"))+std::to_string(cfg.value("port",8081)));HANDLE singleton=CreateMutexW(nullptr,TRUE,mutex_name.c_str());if(!singleton||GetLastError()==ERROR_ALREADY_EXISTS)return 3;
    manager m(cfg,cfgpath);app=&m;SetConsoleCtrlHandler(console_stop,TRUE);
    if(!m.http.bind_to_port(cfg.value("host",std::string("127.0.0.1")),m.port))return 4;
    std::ofstream(m.logs/"light_manager.pid")<<GetCurrentProcessId();m.log.emit("manager_started",{{"pid",GetCurrentProcessId()},{"port",m.port},{"service",m.service_name},{"manager_priority",m.manager_priority}});
    m.worker=std::thread([&]{m.run_controller();});std::thread serving([&]{m.http.listen_after_bind();m.quit=true;});
    WNDCLASSW wc{};wc.lpfnWndProc=window_proc;wc.hInstance=GetModuleHandleW(nullptr);wc.lpszClassName=kind=="d1"?L"d1ManagerWindow":L"LightManagerWindow";RegisterClassW(&wc);
    HWND hwnd=CreateWindowW(wc.lpszClassName,wide(m.service_name).c_str(),0,0,0,0,0,nullptr,nullptr,wc.hInstance,nullptr);
    NOTIFYICONDATAW icon{};icon.cbSize=sizeof(icon);icon.hWnd=hwnd;icon.uID=1;icon.uFlags=NIF_ICON|NIF_MESSAGE|NIF_TIP;icon.uCallbackMessage=WM_APP+1;icon.hIcon=LoadIconW(nullptr,MAKEINTRESOURCEW(32512));wcsncpy_s(icon.szTip,wide(m.service_name).c_str(),_TRUNCATE);Shell_NotifyIconW(NIM_ADD,&icon);
    SetTimer(hwnd,1,250,nullptr);MSG msg;while(GetMessageW(&msg,nullptr,0,0)>0){TranslateMessage(&msg);DispatchMessageW(&msg);}
    m.quit=true;m.abort_requests();m.worker.join();m.http.stop();serving.join();Shell_NotifyIconW(NIM_DELETE,&icon);m.log.emit("manager_stopped");CloseHandle(singleton);return 0;
  }catch(const std::exception&e){std::fprintf(stderr,"manager_error: %s\n",e.what());return 1;}
}
int WINAPI WinMain(HINSTANCE,HINSTANCE,LPSTR,int){int argc=0;auto argv=CommandLineToArgvW(GetCommandLineW(),&argc);if(!argv)return 2;int result=wmain(argc,argv);LocalFree(argv);return result;}
