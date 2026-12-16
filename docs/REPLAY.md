# CPU physics replay · 物理回放校验

[Protocol · 回放协议](PROTOCOL.md) · [Grounding measurements · 定位记录](data/camera/grounding.json) · [Verifier · 校验代码](../streamrua/replay_profile.py)

## Reproduce a check

The historical LIBERO recordings used the OpenBLAS SkylakeX kernel. The same MuJoCo simulation can produce different floating-point results on CPUs that select a different BLAS kernel. The first physical step can already have a different SHA-256. Both physics jobs in [CPU checks](../.github/workflows/ci.yml) select the measured Haswell kernel on runners with AVX2 and FMA before starting Python.

With the simulation environment installed, run the following on an x86-64 Linux host with AVX2 and FMA.

```bash
export OPENBLAS_CORETYPE=Haswell
./run.sh doctor
./run.sh grounding verify --physics
./run.sh replay D01 --all-frames
./run.sh verify-cameras --physics
```

For a comparison against the original recording alone, run `STREAMRUA_STRICT_REPLAY=1 ./run.sh grounding verify --physics`. This disables the alternate reference even when the selected kernel is Haswell. It can reveal the kernel difference above. Leave kernel selection to the host when checking the native default.

## What is checked

- The verifier first compares the recorded and recomputed values. A mismatch can only pass on an explicitly selected Haswell or Zen kernel when the check name, the full original SHA-256 and the full recomputed SHA-256 match a measured pair in the [reference file](../streamrua/replay_profiles.json). New data cannot add entries during verification.
- Each sequence is hashed as one ordered JSON array with sorted object keys, UTF-8 encoding, default ASCII escaping, compact separators and finite numbers. The [tests](../tests/test_replay_profile.py) reject a missing final state, reordered frames, a mixed trajectory, changed inputs and unexpected sub-pixel measurements.
- Grounding regenerates all seven RGB-D views and recomputes the 14 model scores twice, once from each set of measurements. Only 21 of 98 reference XY coordinates differ. The maximum observed difference is under 2 × 10⁻¹³ mm. The RGB hashes, board hashes, crop boxes, measured centers, projected pixels and all 14 scores match exactly.
- The 171 pairs cover 15 categories of archived checks. Over 22 camera episodes (10,441 frames), 8,532 rendered frame hashes and 223 of 291 recomposed observation hashes differ between kernels. The original 291 model inputs are still independently checked. Three transient orange-juice basket contact flags differ. All final contacts and outcomes agree, including 18 successes and four retained failures. No new model generation or timing measurement occurs during replay.

## 在本机排查

历史 LIBERO 录制使用了 OpenBLAS 的 SkylakeX 内核。CPU 选择不同的计算内核时，第一步的数值尾差就可能改变状态摘要。在具备 AVX2 和 FMA 的 Linux x86-64 主机上，可用上面的命令复现 CI。设置 `STREAMRUA_STRICT_REPLAY=1` 可禁用第二份参考结果，只比较原始记录。

校验器先比较原始结果。只有明确选择 Haswell 或 Zen，且检查类别、原始记录摘要和整段重算摘要全部命中已核验的对应关系，才接受第二份结果。没有全局浮点容差。定位检查会重新测量七个场景，并从新旧两组数据分别计算 14 条得分。如果失败，查看日志中的场景种子、差异字段或首个差异记录，再核对仿真环境、输入和控制命令。长回放中的部分渲染像素和三处瞬时接触有差异，最终接触与成功、失败判定均保持一致。
