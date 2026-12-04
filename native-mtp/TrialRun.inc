void require(bool ok, const std::string &message) { if (!ok) throw std::runtime_error(message); }
void generate(model::Runtime &executor, std::span<const uint32_t> prompt, uint32_t limit,
              std::span<const uint32_t> pages, std::span<const std::vector<uint32_t>> tables,
              const char *output) {
  if (prompt.empty() || prompt.size() > 32768 || limit < 2) throw std::invalid_argument("invalid trial length");
  using Clock = std::chrono::steady_clock;
  EngineRequest request;
  request.id = 1;
  request.prompt.assign(prompt.begin(), prompt.end());
  request.maxNewTokens = limit;
  if (const char *v = std::getenv("SPLASH_MTP_PREFILL_WINDOW")) {
    auto window = std::stoul(v);
    if (!window) throw std::runtime_error("head prefill window must be positive");
    mtp_trial::omitPrefix = prompt.size() > window ? prompt.size()-window : 0;
  }
  executor.beginColdRequest(request.modelView(), 0);
  bool finished = false;
  double headPrefill = 0;
  auto start = Clock::now();
  std::vector<uint32_t> emitted;
  for (uint32_t offset = 0; offset < prompt.size();) {
    auto count = std::min<uint32_t>(executor.commandLimits().commandRows, prompt.size() - offset);
    BatchPlan plan{.kind = WorkKind::Prefill, .items = {{1, count, offset}}};
    ModelBatchItem item{1, offset, count, pages, 1};
    item.windowTables = tables;
    item.inputTokens = prompt.subspan(offset, count);
    mtp_trial::skipCapture = offset+count <= mtp_trial::omitPrefix;
    auto r = executor.prefill(plan, std::span(&item, 1)).at(0);
    if (!r.failure.empty() || r.consumedPromptTokens != count) throw std::runtime_error("prefill: " + r.failure);
    if (mtp_trial::fd >= 0 && !r.finished) {
      auto beforeHead = Clock::now();
      bool final = offset+count == prompt.size();
      mtp_trial::prefillChunk(prompt.subspan(offset,count), final ? r.firstToken.value() : prompt[offset+count], final);
      headPrefill += std::chrono::duration<double>(Clock::now()-beforeHead).count();
    }
    offset += count;
    emitted.insert(emitted.end(), r.outputTokens.begin(), r.outputTokens.end());
    if (r.finished) { finished = true; break; }
  }
  auto prefilled = Clock::now();
  uint32_t pos = prompt.size(), cycles = 0, proposed = 0, accepted = 0;
  while (!finished && emitted.size() < limit) {
    BatchPlan plan{.kind = WorkKind::Decode, .items = {{1, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item{1, pos, 0, pages, 1};
    item.windowTables = tables;
    auto r = executor.decode(plan, std::span(&item, 1)).at(0);
    if (!r.failure.empty() || r.outputTokens.empty()) throw std::runtime_error("decode: " + r.failure);
    pos += r.outputTokens.size() - r.outputTokensWithoutKv;
    emitted.insert(emitted.end(), r.outputTokens.begin(), r.outputTokens.end());
    proposed += r.draftedTokens;
    accepted += r.acceptedDraftTokens;
    ++cycles;
    if (r.finished) break;
  }
  auto ended = Clock::now();
  executor.end(1);
  std::ofstream file(output);
  for (auto id : emitted) file << id << '\n';
  if (!file) throw std::runtime_error("write tokens failed");
  double pre = std::chrono::duration<double>(prefilled-start).count();
  double dec = std::chrono::duration<double>(ended-prefilled).count();
  std::printf("prompt=%zu output=%zu cycles=%u proposed=%u accepted=%u head_prefill_s=%.6f prefill_s=%.6f prefill_tps=%.2f decode_s=%.6f decode_tps=%.2f\n",
              prompt.size(), emitted.size(), cycles, proposed, accepted, headPrefill, pre, prompt.size()/pre, dec, (emitted.size()-1)/dec);
}
