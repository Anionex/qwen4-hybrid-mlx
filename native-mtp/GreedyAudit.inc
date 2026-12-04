      // Independent row-wise check, enabled only on audit runs. Read each
      // retained row in path order and compare directly to the target logits.
      if (std::getenv("SPLASH_MTP_AUDIT")) {
        const uint32_t vocab = geometry.target.vocabularySize;
        const auto *all = contents<float>(decodeArena->all(DecodeTensor::Logits), "audit target logits");
        const auto *selected = retainedTokens(laneResult);
        uint32_t kept = 0;
        for (uint32_t row = 0; row < rows; ++row) {
          if (!(laneResult.retainedRows & (1u << row))) continue;
          const auto *scores = all + uint64_t(laneResult.rows.first + row) * vocab;
          uint32_t best = 0, second = 1;
          if (scores[1] > scores[0]) std::swap(best,second);
          for (uint32_t k = 2; k < vocab; ++k) {
            if (scores[k] > scores[best]) {second = best; best = k;}
            else if (scores[k] > scores[second]) second = k;
          }
          if (selected[kept] != best && scores[selected[kept]] != scores[best])
            throw std::runtime_error("greedy selection did not maximize retained target row");
          std::fprintf(stderr,"audit pos=%llu id=%u score=%.8g runner=%u runner_score=%.8g\n",
              static_cast<unsigned long long>(items[lane].logicalPosition+kept+1),
              selected[kept],scores[selected[kept]],second,scores[second]);
          ++kept;
        }
      }
