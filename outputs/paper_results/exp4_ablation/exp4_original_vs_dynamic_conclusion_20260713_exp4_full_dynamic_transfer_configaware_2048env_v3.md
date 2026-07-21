# Exp.4 Original vs Dynamic Transfer Ablation

- Original stamp: `20260713_194540`
- Dynamic transfer stamp: `20260713_exp4_full_dynamic_transfer_configaware_2048env_v3`
- Original task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`, scenarios `1,2,3,4,5,6,7,8`.
- Dynamic transfer task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`, scenarios `11,12,13,14`.
- Evaluation scale: `2048 env × 3 rounds` per scenario/model.

## Comparison table

| Model | Original Succ. | Dynamic Succ. | Transfer Δ | Dynamic Coll. | Dynamic ΔSucc vs Full | Dynamic ΔColl vs Full | Dynamic Off-road | Dynamic Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full HiSAF | 96.60% | 92.39% | -4.21 pp | 6.60% | 0.00 pp | 0.00 pp | 0.65% | 3.1302 |
| Configurable Full | 96.60% | 92.39% | -4.21 pp | 6.60% | 0.00 pp | 0.00 pp | 0.65% | 3.1302 |
| w/o velocity token | 91.12% | 91.45% | 0.32 pp | 6.58% | -0.94 pp | -0.02 pp | 1.09% | 3.0889 |
| w/o latent future rollout | 97.88% | 89.11% | -8.77 pp | 8.99% | -3.27 pp | 2.39 pp | 0.56% | 3.2623 |
| w/o goal cross-attn decoder | 92.44% | 91.90% | -0.55 pp | 6.69% | -0.49 pp | 0.09 pp | 0.51% | 3.2946 |

## Automatic observations

- Full HiSAF dynamic transfer success: **92.39%**, collision: **6.60%**.
- Configurable Full differs from Full by **0.00 pp** success and **0.00 pp** collision, which checks implementation consistency.
- Removing velocity token changes dynamic success by **-0.94 pp** and collision by **-0.02 pp** relative to Full.
- Removing latent future rollout changes dynamic success by **-3.27 pp** and collision by **2.39 pp** relative to Full.
- Removing goal cross-attention decoder changes dynamic success by **-0.49 pp** and collision by **0.09 pp** relative to Full.
- Largest dynamic success degradation among main ablations: **w/o latent future rollout** (-3.27 pp).
- Largest dynamic collision increase among main ablations: **w/o latent future rollout** (2.39 pp).

## Suggested paper conclusion

The dynamic-transfer ablation should be interpreted together with the original benchmark. If the velocity-token and goal-conditioned decoder ablations remain below the full model under dynamic transfer, they provide the strongest evidence that explicit dynamic-state encoding and goal-conditioned decoding are central to robust HiSAF control. The latent future rollout result should be stated according to its observed dynamic-transfer delta: if it is close to or better than the full model, it should be described as non-dominant in the current benchmark; if it drops under dynamic transfer, it can be described as beneficial mainly for unseen dynamic generalization.