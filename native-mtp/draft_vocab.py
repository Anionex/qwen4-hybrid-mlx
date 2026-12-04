"""Two-pass greedy candidate selection for the auxiliary Qwen4 MTP head."""
import mlx.core as mx


class DraftVocabulary:
    """Screen each vocabulary tile on every nth 64-channel group, then score its winner at full width."""

    def __init__(self, tensors, stride, tile, fused_rows=False):
        self.weights, self.scales, self.biases = tensors
        vocab, packed = self.weights.shape
        width = packed * 4
        groups = width // 64
        if width != 2048 or groups % stride or vocab % tile:
            raise ValueError("unsupported draft vocabulary shape")
        self.selected = selected_row_kernel() if fused_rows else None
        self.tile = tile
        self.stride = stride
        self.groups = groups
        self.tile_starts = mx.arange(0, vocab, tile, dtype=mx.uint32)
        self.coarse_weights = mx.contiguous(self.weights.reshape(vocab,groups,16)[:,::stride,:].reshape(vocab,-1))
        self.coarse_scales = mx.contiguous(self.scales[:,::stride])
        self.coarse_biases = mx.contiguous(self.biases[:,::stride])
        mx.eval(self.coarse_weights,self.coarse_scales,self.coarse_biases,self.tile_starts)

    def scores(self, x):
        coarse_x = x.reshape(self.groups,64)[::self.stride].reshape(1,-1)
        scores = mx.quantized_matmul(coarse_x,self.coarse_weights,self.coarse_scales,self.coarse_biases,
                                     transpose=True,bits=8,group_size=64)
        indices = self.tile_starts + mx.argmax(scores.reshape(-1,self.tile),axis=-1)
        if self.selected:
            n = indices.size
            exact, = self.selected(inputs=[x,self.weights,self.scales,self.biases,indices],grid=(n*32,1,1),
                                    threadgroup=(128,1,1),output_shapes=[(n,)],output_dtypes=[mx.bfloat16])
            return indices,exact
        exact = mx.quantized_matmul(x, self.weights[indices],self.scales[indices],self.biases[indices],
                                    transpose=True,bits=8,group_size=64)
        return indices,exact

    def predict(self,x):
        indices, exact = self.scores(x)
        return indices[mx.argmax(exact)]


def selected_row_kernel():
    return mx.fast.metal_kernel(
        name="mtp_selected_q8_rows",
        input_names=["x","weights","scales","biases","indices"],
        output_names=["logits"],
        source="""
        const uint result = thread_position_in_grid.x >> 5;
        const uint lane = thread_index_in_simdgroup;
        const uint row = indices[result];
        const device uint* packed = weights + size_t(row)*512;
        float total = 0.0f;
        for (uint offset = lane; offset < 512; offset += 32) {
            const uint group = offset >> 4;
            const float scale = float(scales[size_t(row)*32+group]);
            const float bias = float(biases[size_t(row)*32+group]);
            uint word = packed[offset];
            const uint first = offset * 4;
            const float4 vals(float(x[first]),float(x[first+1]),float(x[first+2]),float(x[first+3]));
            const float4 q(float(word & 255),float((word>>8) & 255),float((word>>16) & 255),float(word>>24));
            total += scale * dot(q,vals) + bias * dot(float4(1.0f),vals);
        }
        total = simd_sum(total);
        if (lane == 0) logits[result] = bfloat(total);
        """)
