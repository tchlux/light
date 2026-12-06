#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dbghelp.h>
#include <psapi.h>
#include <winhttp.h>
#include "json.hpp"
#include <atomic>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <string>
#include <cstdio>
using json = nlohmann::json;
namespace fs = std::filesystem;
static std::atomic<bool> running{true};
static std::atomic<DWORD> observed_pid{0};
static INTERNET_PORT backend_port=8081;
static BOOL WINAPI stop_monitor(DWORD) { running = false; return TRUE; }
static std::string utc() {
  SYSTEMTIME t; GetSystemTime(&t); char s[40];
  std::snprintf(s, sizeof(s), "%04u-%02u-%02uT%02u:%02u:%02u.%03uZ",
    t.wYear,t.wMonth,t.wDay,t.wHour,t.wMinute,t.wSecond,t.wMilliseconds);
  return s;
}
struct log_writer {
  fs::path path; std::mutex mutex;
  explicit log_writer(fs::path p) : path(std::move(p)) {}
  void emit(const char *event, json data) {
    std::lock_guard<std::mutex> lock(mutex);
    std::error_code ec;
    if (fs::exists(path, ec) && fs::file_size(path, ec) > 16*1024*1024) {
      fs::path old = path; old += ".previous";
      fs::remove(old, ec); fs::rename(path, old, ec);
    }
    std::ofstream out(path, std::ios::app);
    out << json({{"utc",utc()},{"event",event},{"data",data}}).dump() << '\n';
    out.flush();
    if (!out) std::fprintf(stderr,"diagnostic_write_failed=%s\n",path.string().c_str());
  }
};
static json http_snapshot(const wchar_t *endpoint) {
  HINTERNET session=WinHttpOpen(L"Light diagnostics",WINHTTP_ACCESS_TYPE_NO_PROXY,
                               WINHTTP_NO_PROXY_NAME,WINHTTP_NO_PROXY_BYPASS,0);
  if (!session) return {{"error",GetLastError()}};
  WinHttpSetTimeouts(session,1000,1000,1000,1000);
  HINTERNET connection=WinHttpConnect(session,L"127.0.0.1",backend_port,0);
  HINTERNET request=connection ? WinHttpOpenRequest(connection,L"GET",endpoint,
      nullptr,WINHTTP_NO_REFERER,WINHTTP_DEFAULT_ACCEPT_TYPES,0) : nullptr;
  std::string body;
  bool ok=request && WinHttpSendRequest(request,WINHTTP_NO_ADDITIONAL_HEADERS,0,
      WINHTTP_NO_REQUEST_DATA,0,0,0) && WinHttpReceiveResponse(request,nullptr);
  char buffer[8192]; DWORD read=0;
  while (ok) {
    ok=WinHttpReadData(request,buffer,sizeof(buffer),&read)!=FALSE;
    if (!ok || !read) break;
    body.append(buffer,read);
    if (body.size()>1024*1024) { ok=false; break; }
  }
  const DWORD error=ok ? 0 : GetLastError();
  if (request) WinHttpCloseHandle(request);
  if (connection) WinHttpCloseHandle(connection);
  WinHttpCloseHandle(session);
  if (!ok) return {{"error",error}};
  auto result=json::parse(body,nullptr,false);
  return result.is_discarded() ? json({{"error","invalid_json"}}) : result;
}
static std::string module_path(HANDLE file) {
  char path[32768];
  const DWORD n=file ? GetFinalPathNameByHandleA(file,path,sizeof(path),0) : 0;
  return n && n<sizeof(path) ? std::string(path,n) : std::string();
}
static void dump_process(HANDLE process, DWORD pid, DWORD tid,
                         EXCEPTION_RECORD *record, const fs::path &dir,
                         log_writer &log) {
  const fs::path path=dir/("process-"+std::to_string(pid)+"-"+
      std::to_string(GetTickCount64())+".dmp");
  HANDLE file=CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,
                          CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
  CONTEXT context{}; context.ContextFlags=CONTEXT_ALL;
  HANDLE thread=OpenThread(THREAD_GET_CONTEXT,FALSE,tid);
  const bool context_ok=thread && GetThreadContext(thread,&context);
  if (thread) CloseHandle(thread);
  EXCEPTION_POINTERS pointers{record,&context};
  MINIDUMP_EXCEPTION_INFORMATION info{tid,&pointers,FALSE};
  const auto type=static_cast<MINIDUMP_TYPE>(MiniDumpNormal|MiniDumpWithThreadInfo|
      MiniDumpWithUnloadedModules|MiniDumpWithProcessThreadData);
  const bool ok=file!=INVALID_HANDLE_VALUE && MiniDumpWriteDump(process,pid,file,
      type,record && context_ok ? &info : nullptr,nullptr,nullptr);
  const DWORD error=ok ? 0 : GetLastError();
  if (file!=INVALID_HANDLE_VALUE) { FlushFileBuffers(file); CloseHandle(file); }
  log.emit("dump_result",{{"pid",pid},{"path",path.string()},
      {"success",ok},{"error",error},{"exception_context",record && context_ok}});
}
static bool monitor(DWORD pid,const fs::path &dir,log_writer &log) {
  if (!DebugActiveProcess(pid)) {
    log.emit("attach_failed",{{"pid",pid},{"error",GetLastError()}}); return false;
  }
  // Never kill the inference process if this diagnostic helper stops or crashes.
  if (!DebugSetProcessKillOnExit(FALSE)) {
    const DWORD error=GetLastError(); DebugActiveProcessStop(pid);
    log.emit("detach_safety_failed",{{"pid",pid},{"error",error}}); return false;
  }
  observed_pid=pid;
  log.emit("attached",{{"pid",pid},{"kill_on_monitor_exit",false}});
  HANDLE process=nullptr; bool initial_break=true, fatal=false, exited=false;
  while (running && !exited) {
    DEBUG_EVENT event{};
    if (!WaitForDebugEvent(&event,500)) continue;
    DWORD disposition=DBG_CONTINUE;
    switch (event.dwDebugEventCode) {
    case CREATE_PROCESS_DEBUG_EVENT: {
      process=event.u.CreateProcessInfo.hProcess;
      log.emit("process",{{"pid",pid},
        {"image",module_path(event.u.CreateProcessInfo.hFile)},
        {"base",reinterpret_cast<uintptr_t>(event.u.CreateProcessInfo.lpBaseOfImage)}});
      if (event.u.CreateProcessInfo.hFile) CloseHandle(event.u.CreateProcessInfo.hFile);
      if (event.u.CreateProcessInfo.hThread) CloseHandle(event.u.CreateProcessInfo.hThread);
      break;
    }
    case CREATE_THREAD_DEBUG_EVENT:
      if (event.u.CreateThread.hThread) CloseHandle(event.u.CreateThread.hThread);
      break;
    case LOAD_DLL_DEBUG_EVENT:
      log.emit("module_loaded",{{"pid",pid},{"path",module_path(event.u.LoadDll.hFile)},
        {"base",reinterpret_cast<uintptr_t>(event.u.LoadDll.lpBaseOfDll)}});
      if (event.u.LoadDll.hFile) CloseHandle(event.u.LoadDll.hFile);
      break;
    case UNLOAD_DLL_DEBUG_EVENT:
      log.emit("module_unloaded",{{"pid",pid},
        {"base",reinterpret_cast<uintptr_t>(event.u.UnloadDll.lpBaseOfDll)}}); break;
    case EXCEPTION_DEBUG_EVENT: {
      auto &exception=event.u.Exception;
      if (initial_break && exception.dwFirstChance &&
          exception.ExceptionRecord.ExceptionCode==EXCEPTION_BREAKPOINT) {
        initial_break=false; break;
      }
      disposition=DBG_EXCEPTION_NOT_HANDLED;
      if (!exception.dwFirstChance) {
        fatal=true;
        log.emit("unhandled_exception",{{"pid",pid},{"thread",event.dwThreadId},
          {"code",exception.ExceptionRecord.ExceptionCode},
          {"address",reinterpret_cast<uintptr_t>(exception.ExceptionRecord.ExceptionAddress)}});
        dump_process(process,pid,event.dwThreadId,&exception.ExceptionRecord,dir,log);
      }
      break;
    }
    case EXIT_PROCESS_DEBUG_EVENT:
      log.emit("process_exit",{{"pid",pid},{"exit_code",event.u.ExitProcess.dwExitCode},
        {"unhandled_exception_seen",fatal},
        {"cause",fatal ? "unhandled_exception" : "no_unhandled_exception_observed"}});
      // On forced termination memory can already be unavailable. Record the
      // dump attempt and its error instead of claiming a crash stack exists.
      if (!fatal && event.u.ExitProcess.dwExitCode)
        dump_process(process,pid,event.dwThreadId,nullptr,dir,log);
      exited=true; break;
    default: break;
    }
    if (!ContinueDebugEvent(event.dwProcessId,event.dwThreadId,disposition)) {
      log.emit("continue_failed",{{"pid",pid},{"error",GetLastError()}}); break;
    }
  }
  if (!exited) DebugActiveProcessStop(pid);
  if (process) CloseHandle(process);
  log.emit("detached",{{"pid",pid},{"process_exited",exited}});
  observed_pid=0;
  return exited;
}
int main(int argc,char **argv) {
  if (argc!=4 && argc!=5) {
    std::fprintf(stderr,"usage: light_crash_monitor PID_FILE OUTPUT_DIR EXPECTED_EXE [PORT]\n"); return 2;
  }
  if(argc==5){int port=std::atoi(argv[4]);if(port<1||port>65535)return 2;backend_port=static_cast<INTERNET_PORT>(port);}
  const fs::path pid_file=argv[1],dir=argv[2],expected=argv[3];
  fs::create_directories(dir);
  HANDLE lock=CreateFileW((dir/L"monitor.lock").c_str(),GENERIC_WRITE,0,nullptr,
                          OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
  if (lock==INVALID_HANDLE_VALUE) return 3;
  std::ofstream(dir/"monitor.pid") << GetCurrentProcessId() << '\n';
  SetConsoleCtrlHandler(stop_monitor,TRUE);
  log_writer log(dir/"events.jsonl"),snapshots(dir/"snapshots.jsonl");
  log.emit("monitor_started",{{"pid",GetCurrentProcessId()},{"target",expected.string()}});
  std::thread sampler([&] {
    while (running) {
      DWORD pid=observed_pid.load();
      if (pid) {
        json sample={{"pid",pid},{"health",http_snapshot(L"/health")},
                     {"metrics",http_snapshot(L"/metrics")}};
        HANDLE process=OpenProcess(PROCESS_QUERY_INFORMATION|PROCESS_VM_READ,FALSE,pid);
        PROCESS_MEMORY_COUNTERS_EX memory{};
        if (process && GetProcessMemoryInfo(process,(PROCESS_MEMORY_COUNTERS*)&memory,sizeof(memory)))
          sample["memory"]={{"private_bytes",memory.PrivateUsage},{"working_set",memory.WorkingSetSize},
                            {"peak_working_set",memory.PeakWorkingSetSize}};
        if (process) CloseHandle(process);
        snapshots.emit("sample",sample);
      }
      for (int i=0;i<50 && running;++i) Sleep(100);
    }
  });
  DWORD prior=0;
  while (running) {
    DWORD pid=0; std::ifstream(pid_file)>>pid;
    if (pid && pid!=prior) {
      HANDLE process=OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION,FALSE,pid);
      wchar_t path[32768]; DWORD n=32768;
      const bool valid=process && QueryFullProcessImageNameW(process,0,path,&n) &&
        _wcsicmp(fs::absolute(expected).c_str(),path)==0;
      if (process) CloseHandle(process);
      if (valid && monitor(pid,dir,log)) prior=pid;
    }
    for (int i=0;i<10 && running;++i) Sleep(100);
  }
  sampler.join(); CloseHandle(lock);
  return 0;
}
