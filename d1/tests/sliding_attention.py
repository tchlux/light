"""Check that the GPU reads only the previous 255 tokens and the current token."""
from pathlib import Path
import argparse
import json
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Also compare the installed ROCm flash path against the causal mask.")
    parser.add_argument("--library", type=Path, default=Path(__file__).resolve().parents[1] / ".runtime/native/d1_engine.dll")
    args = parser.parse_args()
    report = args.report
    results = []
    torch.set_num_threads(6)
    torch.manual_seed(71)
    torch.classes.load_library(str(args.library.resolve()))
    for width in (54, 257, 520):
        n = width * 2
        q = torch.randn(n, 16, 128).to(torch.bfloat16)
        k = torch.randn(n, 4, 128).to(torch.bfloat16)
        # Keep value rows in a larger projection, as in the live model.
        projection = torch.randn(n, 1024).to(torch.bfloat16)
        v = projection[:, 128:640].reshape(n, 4, 128)
        gpu_v = projection.cuda()[:, 128:640].reshape_as(v)
        got = torch.ops.light_d1.sliding_attention(q.cuda(), k.cuda(), gpu_v, width).cpu()
        def heads(t):
            return t.view(2, width, -1, 128).transpose(1, 2).float()
        delta = torch.arange(width)[:, None] - torch.arange(width)
        ref = F.scaled_dot_product_attention(heads(q), heads(k).repeat_interleave(4, 1),
            heads(v).repeat_interleave(4, 1), attn_mask=(delta >= 0) & (delta < 256))
        ref = ref.transpose(1, 2).reshape_as(got)
        torch.testing.assert_close(got.float(), ref, atol=0.0001, rtol=0.004)
        assert torch.equal(got[0], v[0].repeat_interleave(4, 0))
        assert torch.equal(got[width], v[width].repeat_interleave(4, 0))
        if report:
            args = [x.reshape(2, width, x.size(1), 128).cuda() for x in (q, k, v)]
            previous = torch.ops.aten._flash_attention_forward(*args, None, None, width, width, 0., True, False,
                window_size_left=255, window_size_right=0)[0].cpu().reshape_as(got)
            results.append({"tokens_per_row": width, "rows": 2,
                "native_relative_l2_error": ((got.float()-ref).norm()/ref.norm()).item(),
                "upstream_relative_l2_error": ((previous.float()-ref).norm()/ref.norm()).item()})
    if report:
        report.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
