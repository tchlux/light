#include <windows.h>
#include <cstdlib>
#include <cstring>
int main(int argc,char **argv) {
  Sleep(3000);
  if (argc>1 && !std::strcmp(argv[1],"exception"))
    RaiseException(EXCEPTION_ACCESS_VIOLATION,EXCEPTION_NONCONTINUABLE,0,nullptr);
  if (argc>1 && !std::strcmp(argv[1],"abort")) std::abort();
  if (argc>1 && !std::strcmp(argv[1],"wait")) Sleep(60000);
  return 0;
}
