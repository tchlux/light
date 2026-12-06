"""Compare the Windows SAM 3D replacement operators with Torch references."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipUnless(torch is not None, "Requires the native Torch environment")
class NativeOperatorTest(unittest.TestCase):
    def test_sparse_convolution(self):
        from sam3d.R9700.native_sparse import SparseConvTensor, SubMConv3d
        from torch.nn.functional import conv3d

        generator = torch.Generator().manual_seed(42)
        indices = torch.cartesian_prod(torch.arange(2), *(torch.arange(5),) * 3)
        indices = indices[torch.rand(len(indices), generator=generator) > 0.3].int()
        features = torch.randn(len(indices), 8, generator=generator)
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            data = SparseConvTensor(features.to(device), indices.to(device), (5, 5, 5), 2)
            for size, dilation in ((1, 1), (3, 1), (3, 2)):
                with self.subTest(device=device, size=size, dilation=dilation):
                    model = SubMConv3d(8, 9, size, dilation=dilation)
                    if size == 1:
                        weights = model.weight.reshape(8, 9).T.reshape(9, 8, 1, 1, 1)
                    else:
                        weights = model.weight.permute(0, 4, 1, 2, 3).contiguous()
                    expected = conv3d(data.dense().cpu(), weights, model.bias,
                                      padding=size // 2 * dilation, dilation=dilation)
                    b, z, y, x = indices.long().T
                    with torch.no_grad():
                        result = model.to(device)(data)
                        torch.testing.assert_close(result.features.cpu(), expected[b, :, z, y, x],
                                                   rtol=3e-4, atol=3e-4)
                        if size == 3:
                            self.assertIs(result.neighbors, data.neighbors)

    def test_segmented_attention(self):
        from sam3d.R9700.native_attention import masked_sdpa
        from torch.nn.functional import scaled_dot_product_attention as sdpa

        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                q = torch.randn(1, 12, 2, 32, device=device)
                k = torch.randn(1, 10, 2, 32, device=device)
                v = torch.randn_like(k)
                mask = torch.full((12, 10), float("-inf"), device=device)
                mask[:5, :4] = mask[5:, 4:] = 0
                expected = sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                attn_mask=mask)[0].transpose(0, 1)
                torch.testing.assert_close(masked_sdpa(q, k, v, [5, 7], [4, 6]), expected)

    def test_full_object_attention(self):
        from unittest.mock import patch
        from torch.backends.cuda import SDPAParams, can_use_flash_attention
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        from sam3d.R9700.native_attention import masked_sdpa

        if not torch.cuda.is_available():
            self.skipTest("Requires GPU attention")
        generator = torch.Generator(device="cuda").manual_seed(42)
        options = dict(device="cuda", dtype=torch.float16, generator=generator)
        q, k_self, v_self = torch.randn(1, 769, 3, 16, 64, **options).unbind(2)
        k_cross, v_cross = torch.randn(1, 777, 2, 16, 64, **options).unbind(2)
        for k, v in ((k_self, v_self), (k_cross, v_cross)):
            qt, kt, vt = (tensor.transpose(1, 2) for tensor in (q, k, v))
            if not can_use_flash_attention(SDPAParams(qt, kt, vt, None, 0.0, False, False)):
                self.skipTest("Requires a compatible FlashAttention backend")
            with sdpa_kernel(SDPBackend.MATH):
                reference = masked_sdpa(q, k, v, [q.size(1)], [k.size(1)])
            with patch("sam3d.R9700.native_attention.scaled_dot_product_attention", wraps=sdpa) as attention:
                result = masked_sdpa(q, k, v, [q.size(1)], [k.size(1)])
                attention.assert_called_once()
            torch.testing.assert_close(result, reference, atol=3e-4, rtol=2e-3)


if __name__ == "__main__":
    unittest.main()
