"""Build a single-request trial against the exact sources used by the deployed Splash."""
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
hybrid = here.parent
profile = hybrid / "decode-profile"
repo = hybrid / "splash-subset"
rt = repo / "runtime"
mapped = profile / "strata-mapped"
out = here / "build"
out.mkdir(exist_ok=True)
def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(old)
    return s.replace(old, new)

target = (rt / "model/Qwen4ExpTarget.cpp").read_text()
mark = "metal::MetalBuffer Qwen4ExpTarget::addPrefillEnd(PrefillStep &step) const {"
target = replace(target, mark, mark + """
  mtp_trial::capture(step.graph, step.scratch.streams, step.rows, step.decode != nullptr);""")
target = replace(target, "  // The draft reads a decode step's every row of the layers it captures.", "  if (mtp_trial::linear) return;\n  // The draft reads a decode step's every row of the layers it captures.")
(out / "Target.cpp").write_text('#include "Trial.hpp"\n' + target)

runtime = (profile / "serve-qsa-runtime.cpp").read_text()
begin = runtime.index("  void layOutAnchors(")
end = runtime.index("\n#endif", begin)
layout = runtime[begin:end].replace("layOutAnchors", "layOutMtp")
layout = layout.replace("entries, uint32_t rows)", "entries, uint32_t rows, std::span<const uint32_t> guesses)")
layout = layout.replace("= *laneEntry(entries, lane).pendingToken;", "= depth ? guesses[depth-1] : *laneEntry(entries, lane).pendingToken;")
runtime = runtime[:end+7] + "\n" + layout + "\n" + runtime[end+7:]
mark = "  const ops::StepRows step = choice.step;"
runtime = replace(runtime, mark, """
  std::vector<uint32_t> guesses;
  ops::StepRows step = choice.step;
  if (mtp_trial::linear) {
    if (width != 1 || constrained || Impl::samplingEnabled(*requests[0]) || proposals[0].forced)
      throw std::runtime_error("the MTP trial supports one unconstrained greedy lane");
    const auto &request = *requests[0];
    uint32_t n = mtp_trial::fd < 0 ? 0 : std::min(mtp_trial::depth, request.maxNewTokens - request.generatedTokens - 1);
    guesses = mtp_trial::propose(request.tokens, *request.pendingToken, n);
    step = {1, 1+n, 1+n};
  }""")
mark = "  CommandGraph draft = impl_->newGraph(Impl::GraphSite::DecodeDraft);"
runtime = replace(runtime, mark, mark + """
  if (mtp_trial::linear) {
    impl_->layOutMtp(entries, step.rows, guesses);
  } else""")
runtime = replace(runtime, "      keepChances(entry, lane, laneResult.forcedChain);",
                  "      if (!mtp_trial::linear) keepChances(entry, lane, laneResult.forcedChain);") if "      keepChances(entry, lane, laneResult.forcedChain);" in runtime else runtime
runtime = replace(runtime, "    if (!chunk.capturedRows) return;", "    if (mtp_trial::linear || !chunk.capturedRows) return;")
runtime = replace(runtime, "    encodeDraftStateCommitBatch(graph, entries, items, step);", """    // This single-lane cold benchmark does not produce restorable prefix snapshots.
    if (mtp_trial::linear) return;
    encodeDraftStateCommitBatch(graph, entries, items, step);""")
audit_mark = "      laneResult.failure = invalidSelection({retainedTokens(laneResult), laneResult.retained}, laneResult.rows.first,"
runtime = replace(runtime, audit_mark, (here/"GreedyAudit.inc").read_text()+audit_mark)
marker = "  CommandTicket command = impl_->backend.submitCommandPartsAsync(draft.command(), targetPart, std::move(completion));"
runtime = replace(runtime, marker, """  if (mtp_trial::linear) {
    auto command = impl_->backend.submitCommandAsync(targetPart(), std::move(completion));
    return std::make_unique<DeferredMetalTicket>(std::move(command), std::move(finish), std::move(count));
  }
""" + marker)
(out / "Runtime.cpp").write_text('#include "Trial.hpp"\n' + runtime)

teacher = (repo / "dev/benchmarks/teacher_logits.mm").read_text()
bench = teacher[:teacher.index("// The logits a window collects")]
bench += (here / "TrialRun.inc").read_text() + "\n}\n"
bench += """
int main(int argc, char **argv) {
 @autoreleasepool { try {
  if (argc != 8) throw std::runtime_error("metallib bundle prompt.ids out max_tokens expert_memory depth(-1=DFlash,0=target)");
  const auto tokens = readTokens(argv[3]);
  uint32_t limit = parseNumber(argv[5], "max tokens"), lastEnd = tokens.size() + limit;
  int depth = std::stoi(argv[7]);
  if (depth < -1 || depth > 3 || limit > 2048) throw std::runtime_error("invalid limits");
  mtp_trial::linear = depth >= 0;
  if (depth > 0) {
    mtp_trial::depth = depth;
    mtp_trial::fd = std::stoi(std::getenv("SPLASH_MTP_FD"));
  }
  model::qsaServeLimit = std::max<uint32_t>(lastEnd, 2048);
  model::ModelLoadOptions loadOptions;
  if (std::string_view(argv[6]) != "off") require(tools::takeLoadOption("--expert-memory", argv[6], loadOptions), "expert budget");
  require(tools::takeLoadOption("--ple-memory", "32M", loadOptions), "PLE budget");
  kv::Format format = kv::Format::Int8;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  std::optional<ops::Int8Activations> int8Activations;
"""
bench += teacher[teacher.index("      metal::MetalBackend backend(argv[1]);"):teacher.index("      // The rows its draft reads in place")]
bench += """
  if (mtp_trial::fd >= 0) {
    char ready = 'I';
    mtp_trial::transfer(&ready, 1, true);
    mtp_trial::transfer(&ready, 1, false);
    if (ready != 'R') throw std::runtime_error("MTP head not initialized");
  }
  generate(executor, tokens, limit, pageTable, windowTables, argv[4]);
  return 0;
 } catch(const std::exception &e) { std::cerr << e.what() << '\\n'; return 1; } }
}
"""
(out / "Bench.mm").write_text('#include "Trial.hpp"\n#include "qsa-serve-limit.hpp"\n' + bench)
compiler = ["xcrun", "-sdk", "macosx", "clang++", "-std=c++20", "-O3", "-mmacosx-version-min=26.4",
            "-DSPLASH_QWEN4_DRAFT", *["-I"+str(p) for p in (here, profile, mapped, rt, rt/"model", repo/"dev")]]
sources = [out/"Bench.mm", out/"Runtime.cpp", out/"Target.cpp", mapped/"DFlashDraft.cpp", mapped/"Selector.cpp",
           profile/"draft-q8.cpp", profile/"serve-qsa.cpp"]
subprocess.run(compiler + [*sources, hybrid/"mixed-prefill/MoE.o", hybrid/"mixed-prefill/KernelSelection.o",
               repo/"build/engine/libsplash.a", "-framework","Metal","-framework","Foundation","-framework","IOKit",
               "-framework","IOSurface","-o",out/"splash-mtp"], check=True)
subprocess.run(compiler + ["-dynamiclib", here/"Replay.cpp", "-o", out/"replay.dylib"], check=True)
