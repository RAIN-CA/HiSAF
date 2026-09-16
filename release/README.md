# Released checkpoints

- `loop_seed43/agent_320000_final.pt` - LOOP adapter, training seed 43, 320k iterations.
  The paper reports five training seeds; the others differ only in the RNG seed.
- `locomotion/policy.pt` - the frozen locomotion prior the adapter commands. This is the
  Isaac Lab pretrained flat-terrain Go2 velocity policy, used as-is and never fine-tuned;
  LOOP only emits discrete velocity commands (vx in {-2,0,2}, vy in {-0.8,0,0.8} m/s) to it.
  Point `hisaf.paths.LOCOMOTION_POLICY_PATH` at this file to run without Isaac Lab's copy.

Evaluate:

    MODEL=v8full SEED_TRAIN=43 SCENARIOS="16 17 18" bash scripts/hisaf/run_v8_matrix_x.sh

Use `CKPT_OVERRIDE=<path>` if the adapter checkpoint is not under `outputs/paper_results/`.
Checksums: `MD5SUMS.txt`.
