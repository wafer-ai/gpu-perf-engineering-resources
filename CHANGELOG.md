# Changelog

Versions are tagged in git. Dates are when the change reached `main`.

## V3 - 2026-11-29

New sections

- Sampling and top-k.
- Kernel boundaries and megakernels.
- ThunderKittens, Tawa, and Helion.
- Implementation work on AMD and TPU.
- Correctness and verification, split from Profiling and benchmarking.

Added to open slots

- Compilation and machine code: LLVM NVPTX back end.
- Tensor cores and low precision: CUTLASS Tutorial: Hardware-supported Block-scaling.
- Structured decoding and fairness: XGrammar-2.
- Production systems: Characterizing Cloud-Native LLM Inference at ByteDance.
- AWS Trainium: NKI Library.
- Profiling and benchmarking: Scientific Benchmarking of Parallel Computing Systems.

Replaced

- CuTe layout algebra documentation page with the CuTe Layout Representation and Algebra paper.
- SmoothQuant with MARLIN.
- Accelerating Large Language Model Decoding with Speculative Sampling with Speculative Decoding: Performance or Illusion?
- CacheGen with Strata.
- TPU v4 with Google's TPU model design and optimization guide.
- vLLM multimodal inputs with vLLM-Omni.
- Blackwell architecture brief with the Hopper and Blackwell microbenchmark papers.
- Ultra Ethernet 1.0.3 with Multipath Reliable Connection. Ultra Ethernet moved to the watchlist.

Fixed

- A source is now listed once. The second Etalon link and the second Blackwell Tuning Guide link are gone, and the structure check rejects cross-section duplicates.
- Descriptions of DeepGEMM, DeepEP, and MLPerf Endpoints match what they are today.
- KernelGuard links its repository alongside the paper.
- Issue templates follow the V2 source policy instead of the V1 tiers.
- The README and CONTRIBUTING state the scope: inference.

Frontier, verified 2026-11-29

- NVIDIA Rubin entered the core list: CUDA 13.5 general availability, a system tuning guide, and an MLCommons-verified MLPerf Endpoints result. A kernel-level tuning guide is still on the watchlist.
- AMD MI455X and Helios stay on the watchlist. Systems are shipping, but the only inference result is AMD-run.
- TPU 8t and TPU 8i stay on the watchlist, now with TPU 8tx and TPU 8i Max.
- New watch item: machine-checked proofs of kernel correctness.

## 2026-10-17

- Fixed dead, moved, and non-canonical links.
- Filled open slots with thirteen primary sources and made four replacements.
- Refreshed the Frontier section.

## 2026-09-12

- Added NVFP4 to Quantization.
- Updated the Roofline paper link.
- Removed a duplicated CuTe GEMM tutorial link.

## V2 - 2026-08-23

- Renamed the guide to AI Performance Engineering.
- Replaced the tier taxonomy with an ordered path from one inference request to distributed serving, with a Start here section.
- Made the primary-source and performance-claim rules explicit.
- Added the structure check and the weekly external link check.

## V1 - 2026-01-11

- First release, as a tiered learning guide for GPU performance engineering.
