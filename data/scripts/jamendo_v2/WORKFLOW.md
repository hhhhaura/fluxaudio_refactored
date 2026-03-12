# Jamendo v2 Workflow

## Recommended Workflow (Fastest)

### Step 1: TSV Preparation with CLAP Filtering (18-36 hours)
Uses **original captions** for CLAP scoring - no prompt optimization needed!

```bash
cd /home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/scripts/jamendo_v2
./run_pipeline.sh
```

This creates:
- `train-memmap.tsv` (id, caption, bucket)
- `val-memmap.tsv` (id, caption)
- `test-memmap.tsv` (id, caption)

### Step 2: Feature Extraction (4-8 hours)
Extract audio latents and text embeddings using original captions.

Already included in `run_pipeline.sh`.

### Step 3: Start Training! 🎉
You can start training immediately with the original captions.

### Step 4 (Optional): Add Optimized Prompts Later
While training is running, you can optimize captions and merge them:

```bash
# This takes 10-20 hours but can run in parallel with training
conda run -n ttm python merge_optimized_prompts.py \
    --data_dir /home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2 \
    --batch_size 16
```

This adds `opt_prompt` column to existing TSVs.

### Step 5 (Optional): Re-extract Features with Optimized Prompts
If you want to use optimized prompts for text embeddings:

```bash
conda run -n ttm python extract_jamendo_features_v2.py \
    --data_dir /home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2 \
    --splits train val test \
    --use_opt_prompt
```

## Alternative Workflow (Phase 0 First)

If you want optimized captions from the start:

### Phase 0: Batch Optimize Captions (10-20 hours)
```bash
conda run -n ttm python phase0_optimize_captions.py \
    --mf_json /path/to/jamendo_mf.json \
    --qwen_json /path/to/jamendo_qwen.json \
    --batch_size 16
```

Then uncomment Phase 0 in `run_pipeline.sh` and change:
```bash
--use_original_captions  →  --use_optimized_captions
```

## Timeline Comparison

### Recommended (Original Captions First)
| Step | Time | Can Start Training? |
|------|------|---------------------|
| TSV Prep (CLAP) | 18-36h | No |
| Feature Extraction | 4-8h | No |
| **Start Training** | **0h** | **✅ YES** |
| Optimize Prompts (optional) | 10-20h | ✅ Training running |
| Re-extract Features (optional) | 4-8h | ✅ Can switch later |

**Time to training:** 22-44 hours

### Alternative (Optimized Captions First)
| Step | Time | Can Start Training? |
|------|------|---------------------|
| Phase 0 (Optimize) | 10-20h | No |
| TSV Prep (CLAP) | 18-36h | No |
| Feature Extraction | 4-8h | No |
| **Start Training** | **0h** | **✅ YES** |

**Time to training:** 32-64 hours

## Key Files

### Scripts
- `run_pipeline.sh` - Main pipeline (TSV + features)
- `phase0_optimize_captions.py` - Batch optimize all captions
- `merge_optimized_prompts.py` - Add opt_prompt to existing TSVs
- `prepare_jamendo_tsv_v2_fast.py` - TSV preparation with CLAP
- `extract_jamendo_features_v2.py` - Feature extraction

### Output Files
- `train-memmap.tsv` - Training data (id, caption, [opt_prompt], bucket)
- `val-memmap.tsv` - Validation data (id, caption, [opt_prompt])
- `test-memmap.tsv` - Test data (id, caption, [opt_prompt])
- `train-npz-t5-clap/` - Training features
- `val-npz-t5-clap/` - Validation features
- `test-npz-t5-clap/` - Test features
- `latent_mean.pt`, `latent_std.pt` - Latent statistics

## FAQ

**Q: Should I use original or optimized captions?**
A: Start with original captions to begin training faster. Add optimized prompts later if needed.

**Q: Can I add optimized prompts while training?**
A: Yes! Run `merge_optimized_prompts.py` anytime. You can re-extract features later.

**Q: Do optimized prompts improve CLAP scores?**
A: Optimized prompts are designed for T5/CLAP alignment, but CLAP filtering works fine with original captions too.

**Q: How much does prompt optimization help?**
A: It may improve text-audio alignment, but the main benefit is from CLAP filtering. Test both!

**Q: Can I skip prompt optimization entirely?**
A: Yes! The `caption` column works fine for training. `opt_prompt` is optional.

## Monitoring

Check progress:
```bash
# TSV preparation
tail -f /home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2/logs/*.log

# Prompt optimization (if running)
# Shows progress bar in terminal
```

## Troubleshooting

**CLAP scoring is slow:**
- Expected: ~30-60 seconds per audio
- Total: 18-36 hours for ~53k audio files
- This is normal!

**Prompt optimization is slow:**
- Expected: ~1-2 seconds per unique caption
- Total: 10-20 hours for ~30-40k unique captions
- Run this in parallel with training!

**Out of memory during prompt optimization:**
- Reduce `--batch_size` to 8 or 4
- Use CPU: `--device cpu` (slower but works)
