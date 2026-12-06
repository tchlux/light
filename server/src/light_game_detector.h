#ifndef LIGHT_GAME_DETECTOR_H
#define LIGHT_GAME_DETECTOR_H

#ifndef _WIN32
#error light_game_detector requires Windows
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/* Header-only, single-caller detector. Link advapi32. No process launch,
 * suspension, GPU call, polling thread, or timer. Call scan once per second.
 * Steam manifests identify installed apps, not an authoritative game category;
 * exclude other Steam software with excluded_executables when necessary. */
class light_game_detector {
public:
  struct options {
    std::vector<std::wstring> explicit_executables;
    std::vector<std::wstring> excluded_executables;
    bool discover_steam = true; // false isolates explicit-executable tests
  };
  struct process {
    DWORD pid = 0;
    uint64_t creation_time_100ns = 0;
    std::wstring executable;
    bool descendant = false;
  };
  struct game {
    uint32_t app_id = 0; // zero for an explicit executable
    std::wstring name;
    std::wstring install_path;
    std::vector<process> processes;
  };
  struct statistics {
    uint32_t process_entries = 0, inspected_processes = 0;
    uint32_t inaccessible_processes = 0, catalog_games = 0;
    uint32_t catalog_read_failures = 0, retained_uninspectable = 0;
    bool snapshot_ok = false, scan_limit_reached = false, catalog_limit_reached = false;
  };

  light_game_detector() = default;
  explicit light_game_detector(options config) : config_(std::move(config)) {}
  light_game_detector(const light_game_detector &) = delete;
  light_game_detector &operator=(const light_game_detector &) = delete;
  const statistics &stats() const { return stats_; }

  std::vector<game> scan() {
    const uint64_t now = GetTickCount64();
    stats_ = {};
    if (!catalog_initialized_ || now - catalog_tick_ >= 60000) refresh_catalog(now);
    stats_.catalog_games = static_cast<uint32_t>(catalog_.size());
    stats_.catalog_read_failures = catalog_failures_;
    stats_.catalog_limit_reached = catalog_limited_;
    auto nodes = snapshot();
    std::unordered_multimap<DWORD, size_t> children;
    for (size_t i = 0; i < nodes.size(); ++i) {
      auto &node = nodes[i];
      children.emplace(node.parent, i);
      if (!node.handle || !node.created || excluded(node)) continue;
      auto match = direct_match(node.path);
      if (match) track(node, std::move(match), false);
    }
    // Include recently exited parents, since a launcher can hand off and exit
    // between two snapshots. Parent/child creation and exit times prevent PID
    // reuse from transferring the old game's identity to an unrelated process.
    std::vector<identity> pending;
    pending.reserve(tracked_.size());
    for (const auto &item : tracked_) pending.push_back(item.first);
    for (size_t at = 0; at < pending.size(); ++at) {
      const auto parent_it = tracked_.find(pending[at]);
      if (parent_it == tracked_.end()) continue;
      const auto &parent = parent_it->second;
      FILETIME creation{}, exit{}, kernel{}, user{};
      if (!GetProcessTimes(parent.handle.get(), &creation, &exit, &kernel, &user)) continue;
      const uint64_t ended = ticks(exit);
      const auto range = children.equal_range(parent_it->first.first);
      for (auto child = range.first; child != range.second; ++child) {
        auto &node = nodes[child->second];
        if (!node.handle || !node.created || node.created < parent_it->first.second ||
            (ended && node.created > ended) || excluded(node)) continue;
        const identity id{node.pid, node.created};
        if (tracked_.count(id)) continue;
        const auto app = parent.app;
        track(node, app, true);
        pending.push_back(id);
      }
    }
    std::map<std::wstring, game, insensitive_less> active;
    for (auto it = tracked_.begin(); it != tracked_.end();) {
      auto &entry = it->second;
      const DWORD status = WaitForSingleObject(entry.handle.get(), 0);
      if (status == WAIT_OBJECT_0) {
        if (!entry.ended_tick) entry.ended_tick = now;
        if (now - entry.ended_tick >= 5000) { it = tracked_.erase(it); continue; }
      } else {
        // WAIT_FAILED is not proof of exit. Keep a previously identified game.
        if (status == WAIT_FAILED) ++stats_.retained_uninspectable;
        const auto &app = *entry.app;
        const std::wstring key = std::to_wstring(app.id) + L"|" + app.root + L"|" + app.explicit_path;
        auto &result = active[key];
        result.app_id = app.id; result.name = app.name; result.install_path = app.root;
        result.processes.push_back({it->first.first, it->first.second, entry.path, entry.descendant});
      }
      ++it;
    }
    std::vector<game> result;
    result.reserve(active.size());
    for (auto &item : active) result.push_back(std::move(item.second));
    return result;
  }

private:
  static constexpr size_t max_catalog = 8192, max_processes = 8192;
  static constexpr size_t max_path_bytes = 8 * 1024 * 1024;
  using identity = std::pair<DWORD, uint64_t>;
  class win_handle {
    HANDLE value_ = nullptr;
  public:
    win_handle() = default;
    explicit win_handle(HANDLE value) : value_(value == INVALID_HANDLE_VALUE ? nullptr : value) {}
    ~win_handle() { if (value_) CloseHandle(value_); }
    win_handle(const win_handle &) = delete;
    win_handle &operator=(const win_handle &) = delete;
    win_handle(win_handle &&other) noexcept : value_(other.value_) { other.value_ = nullptr; }
    win_handle &operator=(win_handle &&other) noexcept {
      if (this != &other) { if (value_) CloseHandle(value_); value_ = other.value_; other.value_ = nullptr; }
      return *this;
    }
    HANDLE get() const { return value_; }
    explicit operator bool() const { return value_ != nullptr; }
  };
  struct insensitive_less {
    bool operator()(const std::wstring &a, const std::wstring &b) const {
      return CompareStringOrdinal(a.data(), static_cast<int>(a.size()), b.data(),
                                  static_cast<int>(b.size()), TRUE) == CSTR_LESS_THAN;
    }
  };
  struct app { uint32_t id = 0; std::wstring name, root, explicit_path; };
  struct node {
    DWORD pid = 0, parent = 0;
    uint64_t created = 0;
    std::wstring path, name;
    win_handle handle;
  };
  struct tracked {
    win_handle handle;
    std::shared_ptr<const app> app;
    std::wstring path;
    uint64_t ended_tick = 0;
    bool descendant = false;
  };
  struct vdf_node { std::string key, value; std::vector<vdf_node> children; bool object = false; };
  class vdf_reader {
    const std::string &text_; size_t at_ = 0, nodes_ = 0; bool malformed_ = false;
    bool token(std::string &out, char &kind) {
      out.clear(); kind = 0;
      for (;;) {
        while (at_ < text_.size() && static_cast<unsigned char>(text_[at_]) <= ' ') ++at_;
        if (at_ + 1 < text_.size() && text_[at_] == '/' && text_[at_ + 1] == '/') {
          while (at_ < text_.size() && text_[at_] != '\n') ++at_;
        } else break;
      }
      if (at_ == text_.size()) return false;
      const char first = text_[at_++];
      if (first == '{' || first == '}') { kind = first; return true; }
      kind = 's';
      if (first != '"') {
        out += first;
        while (at_ < text_.size() && static_cast<unsigned char>(text_[at_]) > ' ' &&
               text_[at_] != '{' && text_[at_] != '}') out += text_[at_++];
        return true;
      }
      while (at_ < text_.size()) {
        char ch = text_[at_++];
        if (ch == '"') return true;
        if (ch == '\\' && at_ < text_.size() && (text_[at_] == '\\' || text_[at_] == '"')) ch = text_[at_++];
        out += ch;
      }
      malformed_ = true;
      return false;
    }
    bool object(std::vector<vdf_node> &out, unsigned depth) {
      if (depth > 8) return false;
      for (;;) {
        vdf_node value; char kind = 0;
        if (!token(value.key, kind)) return !malformed_ && depth == 0 && at_ == text_.size();
        if (kind == '}') return depth != 0;
        if (kind != 's' || ++nodes_ > 65536 || !token(value.value, kind)) return false;
        if (kind == '{') { value.object = true; value.value.clear(); if (!object(value.children, depth + 1)) return false; }
        else if (kind != 's') return false;
        out.push_back(std::move(value));
      }
    }
  public:
    explicit vdf_reader(const std::string &text) : text_(text) {}
    bool read(std::vector<vdf_node> &out) { return object(out, 0); }
  };

  options config_;
  statistics stats_;
  std::vector<std::shared_ptr<const app>> catalog_;
  std::vector<std::wstring> exclusions_;
  std::map<identity, tracked> tracked_;
  uint64_t catalog_tick_ = 0;
  uint32_t catalog_failures_ = 0;
  bool catalog_initialized_ = false, catalog_limited_ = false;

  static uint64_t ticks(FILETIME time) { return (uint64_t(time.dwHighDateTime) << 32) | time.dwLowDateTime; }
  static bool equal(const std::wstring &a, const std::wstring &b) {
    return a.size() == b.size() && CompareStringOrdinal(a.data(), static_cast<int>(a.size()),
        b.data(), static_cast<int>(b.size()), TRUE) == CSTR_EQUAL;
  }
  static bool under(const std::wstring &path, const std::wstring &root) {
    return path.size() > root.size() && path[root.size()] == L'\\' &&
        CompareStringOrdinal(path.data(), static_cast<int>(root.size()), root.data(),
                             static_cast<int>(root.size()), TRUE) == CSTR_EQUAL;
  }
  static std::wstring wide(const std::string &text) {
    if (text.empty() || text.size() > 32768) return {};
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (!n) return {};
    std::wstring result(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), result.data(), n);
    return result;
  }
  static std::wstring canonical(const std::wstring &input) {
    if (input.empty() || input.size() >= 32768) return {};
    std::vector<wchar_t> buffer(32768);
    win_handle file(CreateFileW(input.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr));
    DWORD n = file ? GetFinalPathNameByHandleW(file.get(), buffer.data(), static_cast<DWORD>(buffer.size()), FILE_NAME_NORMALIZED) : 0;
    if (!n || n >= buffer.size()) n = GetFullPathNameW(input.c_str(), static_cast<DWORD>(buffer.size()), buffer.data(), nullptr);
    if (!n || n >= buffer.size()) return {};
    std::wstring result(buffer.data(), n);
    if (result.compare(0, 8, L"\\\\?\\UNC\\") == 0) result = L"\\\\" + result.substr(8);
    else if (result.compare(0, 4, L"\\\\?\\") == 0) result.erase(0, 4);
    std::replace(result.begin(), result.end(), L'/', L'\\');
    while (result.size() > 3 && result.back() == L'\\') result.pop_back();
    return result;
  }
  static std::wstring registry_path(HKEY hive, const wchar_t *key, const wchar_t *value, REGSAM view) {
    HKEY handle = nullptr;
    if (RegOpenKeyExW(hive, key, 0, KEY_QUERY_VALUE | view, &handle) != ERROR_SUCCESS) return {};
    wchar_t buffer[32768]; DWORD size = sizeof(buffer), type = 0;
    const LSTATUS status = RegQueryValueExW(handle, value, nullptr, &type, reinterpret_cast<BYTE *>(buffer), &size);
    RegCloseKey(handle);
    if (status != ERROR_SUCCESS || type != REG_SZ || size < sizeof(wchar_t) || size > sizeof(buffer) || size % sizeof(wchar_t)) return {};
    buffer[size / sizeof(wchar_t) - 1] = L'\0';
    return canonical(buffer);
  }
  static const vdf_node *field(const std::vector<vdf_node> &nodes, const char *key) {
    for (const auto &node : nodes) if (_stricmp(node.key.c_str(), key) == 0) return &node;
    return nullptr;
  }
  static uint32_t app_id(const std::string &value) {
    if (value.empty() || value.size() > 10) return 0;
    uint64_t id = 0;
    for (char ch : value) { if (ch < '0' || ch > '9') return 0; id = id * 10 + uint64_t(ch - '0'); }
    return id <= UINT32_MAX ? static_cast<uint32_t>(id) : 0;
  }
  bool read_vdf(const std::filesystem::path &path, std::vector<vdf_node> &nodes) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) { ++catalog_failures_; return false; }
    const auto bytes = input.tellg();
    if (bytes <= 0 || bytes > 1024 * 1024) { ++catalog_failures_; return false; }
    std::string text(static_cast<size_t>(bytes), '\0'); input.seekg(0);
    if (!input.read(text.data(), static_cast<std::streamsize>(text.size()))) { ++catalog_failures_; return false; }
    if (text.compare(0, 3, "\xef\xbb\xbf") == 0) text.erase(0, 3);
    if (!vdf_reader(text).read(nodes)) {
      ++catalog_failures_; return false;
    }
    return true;
  }
  void refresh_catalog(uint64_t now) {
    catalog_tick_ = now; catalog_initialized_ = true; catalog_failures_ = 0; catalog_limited_ = false;
    std::set<std::wstring, insensitive_less> libraries;
    const auto add_library = [&](const std::wstring &path) {
      if (path.empty()) return;
      if (libraries.size() >= 128) { catalog_limited_ = true; return; }
      const auto normalized = canonical(path);
      if (!normalized.empty()) libraries.insert(normalized);
    };
    if (config_.discover_steam) {
      add_library(registry_path(HKEY_CURRENT_USER, L"Software\\Valve\\Steam", L"SteamPath", 0));
      add_library(registry_path(HKEY_LOCAL_MACHINE, L"Software\\Valve\\Steam", L"InstallPath", KEY_WOW64_32KEY));
      add_library(registry_path(HKEY_LOCAL_MACHINE, L"Software\\Valve\\Steam", L"InstallPath", KEY_WOW64_64KEY));
    }
    const auto installations = libraries;
    for (const auto &root : installations) {
      for (const wchar_t *relative : {L"steamapps\\libraryfolders.vdf", L"config\\libraryfolders.vdf"}) {
        const auto path = std::filesystem::path(root) / relative;
        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) continue;
        std::vector<vdf_node> nodes;
        if (!read_vdf(path, nodes)) continue;
        const auto *folders = field(nodes, "libraryfolders");
        if (!folders || !folders->object) continue;
        for (const auto &folder : folders->children) {
          if (folder.key.empty() || folder.key.find_first_not_of("0123456789") != std::string::npos) continue;
          const auto *path_field = folder.object ? field(folder.children, "path") : &folder;
          if (path_field && !path_field->object) add_library(wide(path_field->value));
        }
      }
    }
    std::vector<std::shared_ptr<const app>> next;
    size_t path_bytes = 0;
    const auto append = [&](std::shared_ptr<app> item) {
      const size_t bytes = (item->root.size() + item->name.size() + item->explicit_path.size()) * sizeof(wchar_t);
      if (next.size() >= max_catalog || bytes > max_path_bytes - path_bytes) { catalog_limited_ = true; return; }
      path_bytes += bytes; next.push_back(std::move(item));
    };
    for (const auto &library : libraries) {
      if (library.empty()) continue;
      std::error_code ec;
      const auto steamapps = std::filesystem::path(library) / L"steamapps";
      std::filesystem::directory_iterator it(steamapps, ec), end;
      if (ec) { ++catalog_failures_; continue; }
      for (; it != end; it.increment(ec)) {
        if (ec) { ++catalog_failures_; break; }
        if (next.size() >= max_catalog) { catalog_limited_ = true; break; }
        const auto filename = it->path().filename().wstring();
        if (filename.size() < 16 || filename.compare(0, 12, L"appmanifest_") != 0 ||
            !equal(it->path().extension().wstring(), L".acf")) continue;
        std::vector<vdf_node> nodes;
        if (!read_vdf(it->path(), nodes)) continue;
        const auto *state = field(nodes, "AppState");
        if (!state || !state->object) continue;
        const auto *id = field(state->children, "appid"), *dir = field(state->children, "installdir"), *name = field(state->children, "name");
        if (!id || !dir || !name || id->object || dir->object || name->object) continue;
        const uint32_t number = app_id(id->value);
        if (!number || number == 228980 || number == 250820) continue;
        const std::wstring install = wide(dir->value);
        if (install.empty() || install == L"." || install == L".." || install.find_first_of(L"\\/:") != std::wstring::npos) continue;
        if (equal(install, L"Steamworks Shared") || equal(install, L"SteamVR")) continue;
        auto item = std::make_shared<app>();
        item->id = number; item->name = wide(name->value);
        item->root = canonical((steamapps / L"common" / install).wstring());
        if (!item->root.empty()) append(std::move(item));
      }
    }
    for (const auto &path : config_.explicit_executables) {
      auto item = std::make_shared<app>(); item->explicit_path = canonical(path);
      if (item->explicit_path.empty()) continue;
      item->root = std::filesystem::path(item->explicit_path).parent_path().wstring();
      item->name = std::filesystem::path(path).filename().wstring();
      append(std::move(item));
    }
    exclusions_.clear();
    for (const auto &path : config_.excluded_executables) {
      auto normalized = canonical(path); if (!normalized.empty()) exclusions_.push_back(std::move(normalized));
    }
    catalog_ = std::move(next);
  }
  bool excluded(const node &value) const {
    for (const auto &path : exclusions_) if (equal(path, value.path)) return true;
    for (const auto &candidate : catalog_)
      if (!candidate->explicit_path.empty() && equal(candidate->explicit_path, value.path)) return false;
    const std::wstring base = value.path.empty() ? value.name : std::filesystem::path(value.path).filename().wstring();
    for (const wchar_t *name : {L"steam.exe", L"steamservice.exe", L"steamwebhelper.exe", L"gameoverlayui.exe",
         L"vrserver.exe", L"vrmonitor.exe", L"vrcompositor.exe", L"vrdashboard.exe", L"vrwebhelper.exe",
         L"steamerrorreporter.exe", L"steamerrorreporter64.exe", L"setup.exe", L"install.exe",
         L"installer.exe", L"dxsetup.exe", L"beservice.exe", L"easyanticheat.exe", L"easyanticheat_eos.exe"})
      if (equal(base, name)) return true;
    for (const wchar_t *prefix : {L"unins", L"vcredist", L"vc_redist", L"ueprereqsetup", L"unitycrashhandler", L"crashreportclient"}) {
      const std::wstring text(prefix);
      if (base.size() >= text.size() && equal(base.substr(0, text.size()), text)) return true;
    }
    for (const auto &component : std::filesystem::path(value.path))
      for (const wchar_t *name : {L"_CommonRedist", L"redist", L"redistributables", L"Steamworks Shared", L"SteamVR"})
        if (equal(component.wstring(), name)) return true;
    return false;
  }
  std::shared_ptr<const app> direct_match(const std::wstring &path) const {
    if (path.empty()) return {};
    std::shared_ptr<const app> best;
    for (const auto &candidate : catalog_) {
      if ((!candidate->explicit_path.empty() && equal(path, candidate->explicit_path)) ||
          (candidate->explicit_path.empty() && under(path, candidate->root))) {
        if (!best || !candidate->explicit_path.empty() || candidate->root.size() > best->root.size()) best = candidate;
      }
    }
    return best;
  }
  std::vector<node> snapshot() {
    std::vector<node> result;
    win_handle snapshot_handle(CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0));
    if (!snapshot_handle) return result;
    PROCESSENTRY32W item{}; item.dwSize = sizeof(item);
    if (!Process32FirstW(snapshot_handle.get(), &item)) return result;
    stats_.snapshot_ok = true;
    std::vector<wchar_t> path(32768);
    size_t stored_bytes = 0;
    do {
      if (result.size() >= max_processes) { stats_.scan_limit_reached = true; break; }
      ++stats_.process_entries;
      node value; value.pid = item.th32ProcessID; value.parent = item.th32ParentProcessID; value.name = item.szExeFile;
      value.handle = win_handle(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, value.pid));
      FILETIME creation{}, exit{}, kernel{}, user{};
      if (value.handle && GetProcessTimes(value.handle.get(), &creation, &exit, &kernel, &user)) {
        value.created = ticks(creation);
        DWORD size = static_cast<DWORD>(path.size());
        if (QueryFullProcessImageNameW(value.handle.get(), 0, path.data(), &size)) {
          if (size * sizeof(wchar_t) <= max_path_bytes - stored_bytes) {
            value.path = canonical(std::wstring(path.data(), size));
            stored_bytes += value.path.size() * sizeof(wchar_t);
            ++stats_.inspected_processes;
          } else stats_.scan_limit_reached = true;
        } else ++stats_.inaccessible_processes;
      } else ++stats_.inaccessible_processes;
      result.push_back(std::move(value));
    } while (Process32NextW(snapshot_handle.get(), &item));
    return result;
  }
  void track(node &value, std::shared_ptr<const app> matched, bool descendant) {
    const identity id{value.pid, value.created};
    auto existing = tracked_.find(id);
    if (existing != tracked_.end()) return;
    tracked record; record.handle = std::move(value.handle); record.app = std::move(matched);
    record.path = value.path; record.descendant = descendant;
    tracked_.emplace(id, std::move(record));
  }
};
#endif
