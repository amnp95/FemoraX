#pragma once

// The few POSIX functions FemoraX's tests and benchmarks use, for MSVC builds only (the
// directory is on the include path only when MSVC compiles; CMakeLists.txt). Not for src/:
// the program's own code handles Windows where it needs to.

#include <process.h>  // _getpid

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

inline int getpid() { return _getpid(); }

// The computer's name from the environment, without Winsock.
inline int gethostname(char* name, std::size_t len) {
  const char* c = std::getenv("COMPUTERNAME");
  if (!name || len == 0) return -1;
  std::snprintf(name, len, "%s", c ? c : "unknown");
  return 0;
}

inline int setenv(const char* name, const char* value, int overwrite) {
  if (!overwrite && std::getenv(name)) return 0;
  return _putenv_s(name, value) == 0 ? 0 : -1;
}

inline int unsetenv(const char* name) { return _putenv_s(name, "") == 0 ? 0 : -1; }
