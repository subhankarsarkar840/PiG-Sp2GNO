# Quick Reference: Plate Ablation Study

## 🚀 Quick Start (Copy-Paste Ready)

```bash
cd /home/subhankar/PI-Sp2GNO_review_1_changing/PI_Sp2GNO/pigno/experiments/Plate_variable_geo
conda activate BGCN_torch
python ablation_stochastic_projection_plate.py
```

## 📊 What Gets Tested

| Parameter | Values | Count |
|-----------|--------|-------|
| **Radius (r)** | 0.5, 0.75, 1.0, 1.25, 1.5 | 5 |
| **Neighbors (N_b)** | 8, 12, 16, 20, 24 | 5 |
| **Total Configs** | | **25** |

## ⏱️ Time Estimates

- **Per config**: 15-30 minutes
- **Total**: 6-12 hours
- **Can interrupt**: ✅ Yes (saves after each config)

## 📁 Output Files

```
ablation_logs/stochastic_projection_ablation_plate_YYYYMMDD_HHMMSS/
├── ablation_results.csv          ← Main results
├── ablation_results_pivot.csv    ← Easy-to-read table
├── ablation_heatmap.pdf          ← Visualization
└── ablation_study.log            ← Detailed log
```

## 🔍 Find Best Config

```bash
# After completion, check the pivot table
cat ablation_logs/stochastic_projection_ablation_plate_*/ablation_results_pivot.csv
```

Look for the **lowest value** = best configuration.

## ✏️ Apply Results

After finding optimal (N_b*, r*), edit `train_physics_GANO_plate_interpolate.py`:

```python
# Around line 130, replace:
gf = gradfree_fun.gradientfree().cuda()

# With:
class CustomGradFree(gradfree_fun.gradientfree):
    def __init__(self):
        super(CustomGradFree, self).__init__()
        self.nr = <optimal_N_b>      # e.g., 16
        self.radius = <optimal_r>     # e.g., 1.0

gf = CustomGradFree().cuda()
```

## 🛠️ Customization

To change hyperparameter ranges, edit line 54-55:

```python
radius_values = [0.5, 0.75, 1.0, 1.25, 1.5]      # Modify this
neighbor_values = [8, 12, 16, 20, 24]            # Modify this
```

To change training epochs, edit line 65:

```python
epochs = 1000  # Reduce to 500-800 for faster runs
```

## 🐛 Common Issues

| Problem | Solution |
|---------|----------|
| Environment not activated | `conda activate BGCN_torch` |
| CUDA OOM | Reduce `epochs` to 500 |
| Import errors | Check you're in correct directory |
| Data not found | Verify: `raw_data/PI-GANO/Plate/plate_stress_DG.mat` |

## 📖 Documentation

- **Full guide**: [ABLATION_STUDY_README.md](ABLATION_STUDY_README.md)
- **Summary**: [ABLATION_SUMMARY.md](ABLATION_SUMMARY.md)
- **Comparison**: [../ABLATION_STUDY_COMPARISON.md](../ABLATION_STUDY_COMPARISON.md)

## 🎯 Success Criteria

The ablation study is complete when you have:
- ✅ CSV file with 25 rows (one per config)
- ✅ Pivot table showing all results
- ✅ Heatmap visualization
- ✅ Identified best (N_b, r) configuration

## 💡 Expected Outcome

A table like this:

```
N_b  | r=0.5  | r=0.75 | r=1.0  | r=1.25 | r=1.5
-----|--------|--------|--------|--------|-------
8    | 0.0234 | 0.0198 | 0.0187 | 0.0192 | 0.0201
12   | 0.0189 | 0.0156 | 0.0142 | 0.0145 | 0.0159
16   | 0.0167 | 0.0138 | 0.0129 | 0.0134 | 0.0148  ← Best
20   | 0.0171 | 0.0141 | 0.0135 | 0.0139 | 0.0151
24   | 0.0178 | 0.0149 | 0.0142 | 0.0146 | 0.0157
```

Best config: **N_b=16, r=1.0** with loss **0.0129**

---

**Files Created**: 4  
**Ready to Run**: ✅  
**Tested**: ⚠️ Run `bash test_ablation_setup.sh` first
