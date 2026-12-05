// NVFP4 storage for Qwen4: two 256-dimensional KV heads, 32 tokens per page.
// E2M1 and E4M3 conversion adapted from MLX (MIT, Copyright © 2023 Apple Inc.).
struct Nvfp4HeadPage {
  static constexpr constant uint rowBytes = 128;
  static constexpr constant uint rowScales = 16;
  static constexpr constant uint dataBytes = 2 * SplashKvPageTokens * rowBytes;
  static constexpr constant uint scaleBytes = 2 * SplashKvPageTokens * rowScales;
  device uchar *keys, *keyScales, *values, *valueScales;

  Nvfp4HeadPage(SplashKvPage entry, SplashKvLayer layer, uint head) {
    const uint page = splash_kv_page_index(entry);
    device uchar *base = splash_kv_extent(entry, page) + layer.offset;
    const uint first = head * SplashKvPageTokens;
    keys = base + splash_kv_offset(layer.extent_pages, dataBytes, scaleBytes, 0, SPLASH_KV_KEYS, page) + first * rowBytes;
    keyScales = base + splash_kv_offset(layer.extent_pages, dataBytes, scaleBytes, 0, SPLASH_KV_KEY_SCALES, page) + first * rowScales;
    values = base + splash_kv_offset(layer.extent_pages, dataBytes, scaleBytes, 0, SPLASH_KV_VALUES, page) + first * rowBytes;
    valueScales = base + splash_kv_offset(layer.extent_pages, dataBytes, scaleBytes, 0, SPLASH_KV_VALUE_SCALES, page) + first * rowScales;
  }
};

struct fp4_e2m1 {
  fp4_e2m1(float x) thread {
    if (metal::isnan(x)) {
      bits = 0x7;
      return;
    }

    const uint8_t sign_bit = (metal::signbit(x)) ? 0x8 : 0x0;
    x = metal::abs(x);

    if (x > 5.0f) {
      bits = 0x7;
    } else if (x >= 3.5f) {
      bits = 0x6;
    } else if (x > 2.5f) {
      bits = 0x5;
    } else if (x >= 1.75f) {
      bits = 0x4;
    } else if (x > 1.25f) {
      bits = 0x3;
    } else if (x >= 0.75f) {
      bits = 0x2;
    } else if (x > 0.25f) {
      bits = 0x1;
    } else {
      bits = 0x0;
    }
    bits |= sign_bit;
  }

  uint8_t bits;
};
struct fp8_e4m3 {
  template <typename T>
  fp8_e4m3(T f) thread {
    // From PyTorch
    // https://github.com/pytorch/pytorch/blob/e3643e1e0e923f0fc063dfab6f45c956d568919d/c10/util/Float8_e4m3fn.h#L148
    uint32_t fp8_max = 543 << 21;
    uint32_t denorm_mask = 141 << 23;
    uint32_t f_bits = as_type<uint32_t>(static_cast<float>(f));
    uint32_t sign = f_bits & 0x80000000;
    f_bits ^= sign;
    if (f_bits >= fp8_max) {
      bits = (f_bits > 0x7F800000) ? 0x7F : 0x7E;
    } else {
      if (f_bits < (121 << 23)) {
        f_bits = as_type<uint32_t>(
            as_type<float>(f_bits) + as_type<float>(denorm_mask));
        bits = static_cast<uint8_t>(f_bits - denorm_mask);
      } else {
        // resulting mantissa is odd
        uint8_t mant_odd = (f_bits >> 20) & 1;
        f_bits += ((uint32_t)(7 - 127) << 23) + 0x7FFFF;
        f_bits += mant_odd;
        bits = static_cast<uint8_t>(f_bits >> 20);
      }
    }
    bits |= static_cast<uint8_t>(sign >> 24);
  }

  operator half() thread {
    uint16_t v = bits & 127;
    uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return converted * 256.0;
  }

  operator bfloat() thread {
    return static_cast<bfloat>(this->operator half());
  }

  operator float() thread {
    return static_cast<float>(this->operator half());
  }

  uint8_t bits;
};

inline void nvfp4_write(device uchar *data, device uchar *scales, uint token, uint dim, uint lane, float x) {
  float low = simd_max(lane < 16 ? abs(x) : 0.0f);
  float high = simd_max(lane >= 16 ? abs(x) : 0.0f);
  fp8_e4m3 scale((lane < 16 ? low : high) / 6.0f);
  if (dim % 16 == 0) scales[token * Nvfp4HeadPage::rowScales + dim / 16] = scale.bits;
  float factor = float(scale);
  uchar nibble = fp4_e2m1(x * (factor > 0 ? 1.0f / factor : 0.0f)).bits;
  uchar adjacent = simd_shuffle_down(nibble, 1);
  if (dim % 2 == 0) data[token * Nvfp4HeadPage::rowBytes + dim / 2] = nibble | (adjacent << 4);
}
