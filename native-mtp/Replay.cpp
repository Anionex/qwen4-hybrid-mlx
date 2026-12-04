// Exercise the exact chain handoff used in the Splash benchmark with saved
// final residual rows. A fresh process starts at a cold prefill for each run.
#include "Trial.hpp"
#include <cstdio>
extern "C" int replay_mtp(int socketFd, const uint32_t *history, uint32_t position,
                          uint32_t bonus, uint32_t count, const float *rows, uint32_t n,
                          uint32_t *output) {
  using namespace splash::mtp_trial;
  try {
    if (socketFd < 0 || !n || position != priorPosition+n || !count || count > 3)
      throw std::invalid_argument("invalid replay frame");
    fd = socketFd;
    auto &captured = priorPosition ? verified : prompt;
    captured.assign(rows, rows + size_t(n)*columns);
    auto guesses = propose({history,position},bonus,count);
    std::copy(guesses.begin(),guesses.end(),output);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr,"MTP replay: %s\n",e.what());
    return 1;
  }
}
