#pragma once
#include "metal/CommandGraph.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <sys/socket.h>
#include <vector>

// A single cold greedy request in the experiment executable owns this state.
// The deployed API doesn't link this adapter.
namespace splash::mtp_trial {
inline int fd = -1;
inline bool linear = false;
inline uint32_t depth = 3;
inline constexpr uint32_t columns = 8192;
inline std::vector<float> prompt, verified;
inline uint32_t priorPosition = 0;
inline bool hasPrefilledSeed = false;
inline uint32_t omitPrefix = 0;
inline bool skipCapture = false;

inline void capture(metal::CommandGraph &graph, metal::MetalBuffer buffer, uint32_t rows, bool decode) {
  if (fd < 0 || (!decode && skipCapture)) return;
  graph.host([buffer, rows, decode] {
    const auto *first = static_cast<const float *>(buffer.contents());
    auto &out = decode ? verified : prompt;
    if (decode) out.clear();
    size_t count = size_t(rows) * columns;
    if (!first || buffer.sizeBytes() < count * sizeof(float) || out.size() + count > size_t(2048) * columns)
      throw std::runtime_error("invalid MTP final residual capture");
    out.insert(out.end(), first, first + count);
  });
}

inline void transfer(void *data, size_t bytes, bool writing) {
  auto *ptr = static_cast<char *>(data);
  while (bytes) {
    ssize_t n = writing ? send(fd, ptr, bytes, 0) : recv(fd, ptr, bytes, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("MTP worker disconnected");
    ptr += n;
    bytes -= n;
  }
}

inline void prefillChunk(std::span<const uint32_t> ids, uint32_t next, bool final) {
  if (fd < 0) return;
  auto rows = static_cast<uint32_t>(ids.size());
  if (priorPosition+rows <= omitPrefix) {
    priorPosition += rows;
    prompt.clear();
    return;
  }
  if (!rows || prompt.size() != size_t(rows)*columns) throw std::runtime_error("MTP prefill layout mismatch");
  uint32_t drop = omitPrefix > priorPosition ? omitPrefix-priorPosition : 0;
  uint32_t sent = rows-drop;
  bool startsAtTail = omitPrefix && priorPosition+drop == omitPrefix;
  std::array<uint32_t,5> header{startsAtTail ? 4u : 2u,sent,next,final ? 1u : 0u,priorPosition+rows};
  transfer(header.data(),sizeof(header),true);
  std::vector<uint32_t> tokens(ids.begin()+drop,ids.end());
  transfer(tokens.data(),tokens.size()*sizeof(uint32_t),true);
  transfer(prompt.data()+size_t(drop)*columns,size_t(sent)*columns*sizeof(float),true);
  prompt.clear();
  uint32_t ack = 0;
  transfer(&ack,sizeof(ack),false);
  if (ack != priorPosition+rows) throw std::runtime_error("MTP head did not prefill the complete chunk");
  priorPosition = ack;
  hasPrefilledSeed = final;
}

inline std::vector<uint32_t> propose(std::span<const uint32_t> history, uint32_t bonus, uint32_t count) {
  if (fd < 0) return {};
  const bool first = priorPosition == 0;
  const uint32_t pos = static_cast<uint32_t>(history.size());
  if (hasPrefilledSeed) {
    if (pos != priorPosition) throw std::runtime_error("MTP prefill and verify positions differ");
    std::array<uint32_t,5> h{3,0,bonus,count,pos};
    transfer(h.data(),sizeof(h),true);
    hasPrefilledSeed = false;
    std::vector<uint32_t> guesses(count);
    transfer(guesses.data(),count*sizeof(uint32_t),false);
    for (auto token : guesses) if (token >= 248320) throw std::runtime_error("invalid MTP token");
    return guesses;
  }
  if (pos <= priorPosition) throw std::runtime_error("MTP position did not advance");
  const uint32_t rows = pos - priorPosition;
  auto &hidden = first ? prompt : verified;
  if (hidden.size() < size_t(rows) * columns || (first && hidden.size() != size_t(rows) * columns))
    throw std::runtime_error("MTP residual rows do not match committed tokens");
  std::array<uint32_t, 5> header{first, rows, bonus, count, pos};
  transfer(header.data(), sizeof(header), true);
  std::vector<uint32_t> ids(history.end()-rows, history.end());
  transfer(ids.data(), size_t(rows) * sizeof(uint32_t), true);
  transfer(hidden.data(), size_t(rows) * columns * sizeof(float), true);
  if (first) std::vector<float>().swap(prompt);
  priorPosition = pos;
  std::vector<uint32_t> guesses(count);
  transfer(guesses.data(), count * sizeof(uint32_t), false);
  for (auto token : guesses) if (token >= 248320) throw std::runtime_error("invalid MTP token");
  return guesses;
}
}
