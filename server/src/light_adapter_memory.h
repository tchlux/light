#pragma once
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <vector>
#include <string>
#include <cstdio>

// Match the discrete AMD adapter's DXGI LUID to the
// Windows adapter counter; HIP free memory is not cross-process accounting.
class light_adapter_memory {
  PDH_HQUERY query_=nullptr;
  PDH_HCOUNTER counter_=nullptr;
  std::wstring prefix_;
public:
  std::wstring observed_names;
  long status=0;
  uint64_t total=0, used=0;
  bool valid=false;
  light_adapter_memory() {
    IDXGIFactory1 * factory=nullptr;
    if(FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1),(void**)&factory)))return;
    DXGI_ADAPTER_DESC1 chosen{};
    for(UINT i=0;;++i) {
      IDXGIAdapter1 * adapter=nullptr;
      if(factory->EnumAdapters1(i,&adapter)==DXGI_ERROR_NOT_FOUND)break;
      if(!adapter)break;
      DXGI_ADAPTER_DESC1 desc{};
      if(SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId==0x1002 &&
          desc.DedicatedVideoMemory>chosen.DedicatedVideoMemory)chosen=desc;
      adapter->Release();
    }
    factory->Release();
    total=chosen.DedicatedVideoMemory;
    if(!total)return;
    wchar_t name[96];swprintf_s(name,L"luid_0x%08x_0x%08x_phys_",(unsigned)chosen.AdapterLuid.HighPart,chosen.AdapterLuid.LowPart);
    prefix_=name;
    if(PdhOpenQueryW(nullptr,0,&query_)!=ERROR_SUCCESS)return;
    status=PdhAddEnglishCounterW(query_,L"\\GPU Adapter Memory(*)\\Dedicated Usage",0,&counter_);
    if(status!=ERROR_SUCCESS)counter_=nullptr;
  }
  ~light_adapter_memory(){if(query_)PdhCloseQuery(query_);}
  void sample() {
    valid=false;
    if(!counter_)return;
    status=PdhCollectQueryData(query_);if(status!=ERROR_SUCCESS)return;
    DWORD bytes=0,count=0;
    status=PdhGetFormattedCounterArrayW(counter_,PDH_FMT_LARGE,&bytes,&count,nullptr);if(status!=PDH_MORE_DATA)return;
    std::vector<unsigned char> storage(bytes);
    auto values=reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W *>(storage.data());
    status=PdhGetFormattedCounterArrayW(counter_,PDH_FMT_LARGE,&bytes,&count,values);if(status!=ERROR_SUCCESS)return;
    used=0;
    observed_names.clear();
    for(DWORD i=0;i<count;++i) {
      std::wstring instance=values[i].szName;
      for(auto & c:instance)c=towlower(c);
      observed_names+=instance+L";";
      if(instance.rfind(prefix_,0)!=0)continue;
      if(values[i].FmtValue.CStatus!=PDH_CSTATUS_VALID_DATA && values[i].FmtValue.CStatus!=PDH_CSTATUS_NEW_DATA)return;
      if(values[i].FmtValue.largeValue<0)return;
      used+=values[i].FmtValue.largeValue;valid=true;
    }
  }
  uint64_t free_bytes() const {return used<total?total-used:0;}
};
