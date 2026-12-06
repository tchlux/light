# RDNA4 quantized matrix multiplication

This library supplies Q8_1 activation packing and the RDNA4 matrix kernels
for Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, and IQ4_XS. The caller supplies the
device launch limits and stream through `light_mmq_launch_context`.

The kernel source is based on llama.cpp commit
`5a32f7b66ef6cfb3e60deea26e3454cc6ad3438c`. The local launch adapter
uses explicit device properties and fixed RDNA4 specializations.
See `upstream/LICENSE` and `upstream/FILE_SHA256.txt`.
