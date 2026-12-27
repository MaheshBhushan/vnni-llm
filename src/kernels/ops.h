#pragma once
#include <cstddef>
#include <cstdint>

namespace mk {

// y = x * rsqrt(mean(x^2) + eps) * weight      (x, y may alias)
void rmsnorm(float* y, const float* x, const float* weight, int n, float eps);

// In-place softmax over x[0..n)
void softmax(float* x, int n);

// gate = silu(gate) * up, elementwise, in-place into gate
void silu_mul(float* gate, const float* up, int n);

// NeoX-style rotary embedding applied in-place to one head of size head_dim
// at absolute position pos. Pairs are (i, i + head_dim/2).
void rope(float* head, int head_dim, int pos, float theta_base);

// rope() split in two: the cos/sin pairs depend only on (head_dim, pos,
// theta_base), so a forward pass computes them once (cos[0..hd/2) followed by
// sin[0..hd/2) in `cs`) and applies them to every head of every layer.
void rope_table(float* cs, int head_dim, int pos, float theta_base);
void rope_apply(float* head, int head_dim, const float* cs);

// dst[i] = bf16_to_f32(src[i])
void bf16_row_to_f32(float* dst, const uint16_t* src, int n);

} // namespace mk
