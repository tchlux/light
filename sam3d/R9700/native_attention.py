"""Segmented sparse attention using stock AMD PyTorch on Windows."""

from torch import cat
from torch.backends.cuda import SDPAParams, can_use_flash_attention, flash_sdp_enabled
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


_MAX_SCORE_ELEMENTS = 8_388_608


def masked_sdpa(q, k, v, q_seqlen, kv_seqlen):
    """Apply independent softmax per segment with a bounded query workspace."""
    q = q.permute(0, 2, 1, 3)
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)
    # The full-object denoiser has one segment. Flash attention tiles its
    # workspace internally, so it can process all query rows in one launch.
    if (q.is_cuda and len(q_seqlen) == len(kv_seqlen) == 1
            and q_seqlen[0] == q.size(2) and kv_seqlen[0] == k.size(2)
            and q.size(1) * q.size(2) * k.size(2) > _MAX_SCORE_ELEMENTS
            and flash_sdp_enabled()
            and can_use_flash_attention(SDPAParams(q, k, v, None, 0.0, False, False))):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return scaled_dot_product_attention(q, k, v)[0].transpose(0, 1)

    result = []
    q_start, kv_start = 0, 0
    for nq, nk in zip(q_seqlen, kv_seqlen, strict=True):
        keys = k[:, :, kv_start:kv_start + nk]
        values = v[:, :, kv_start:kv_start + nk]
        queries = q[:, :, q_start:q_start + nq]
        # The math backend can materialize float32 scores for half inputs.
        rows = max(1, _MAX_SCORE_ELEMENTS // max(1, q.shape[1] * nk))
        result.extend(scaled_dot_product_attention(block, keys, values)
                      for block in queries.split(rows, dim=2))
        q_start += nq
        kv_start += nk
    return cat(result, dim=2).permute(0, 2, 1, 3)[0]
