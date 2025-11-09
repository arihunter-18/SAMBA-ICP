# ICP-SAMBA Quick Start Guide

## 🚀 Run in 3 Commands

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify datasets are present
ls Dataset/*.csv

# 3. Run comprehensive experiments (Baseline vs ICP on all datasets)
python run_icp_experiments.py
```

## 📊 What to Expect

**Console Output:**
```
Dataset: combined_dataframe_IXIC
ICP Enabled: False
Number of features (post-ICP): 82
... training ...
Results: MAE=0.0234, RMSE=0.0412, IC=0.1823, RIC=0.1654

Dataset: combined_dataframe_IXIC  
ICP Enabled: True
ICP selected 28 features from 82
Number of features (post-ICP): 28
... training ...
Results: MAE=0.0227, RMSE=0.0395, IC=0.1948, RIC=0.1763

SUMMARY:
IXIC: RMSE: +4.1% (reduction, lower is better)
      IC: +6.9% (improvement, higher is better)
      RIC: +6.6% (improvement, higher is better)
```

**Output Files:**
- `icp_experiment_results.csv`: All metrics for 6 runs
- `logs/*/`: Training logs per experiment
- `samba_results.txt`: Final aggregated metrics

## ⚙️ Configuration Options

### Default (Recommended)
Already configured in `main.py`:
```python
config.use_icp = True
config.icp_alpha = 0.05           # FDR threshold
config.icp_env_bins = 3           # Low/Med/High volatility
config.icp_lookback = 21          # 21-day rolling vol
config.icp_min_features = 20      # Min features to keep
```

### If Too Few Features Selected
```python
config.icp_alpha = 0.10           # Relax threshold
config.icp_min_features = 25      # Increase minimum
```

### If Too Many Features (not reducing enough)
```python
config.icp_alpha = 0.01           # Stricter threshold
config.icp_lookback = 30          # Longer window = more stable
```

## 🔍 Troubleshooting

**Error: "No datasets found"**
```bash
# Check Dataset folder exists
mkdir -p Dataset
# Ensure CSVs are present
ls Dataset/*.csv
```

**Error: "ValueError: Single-file mode requires valid csv_file"**
```python
# In main.py, ensure dataset_file path is correct:
dataset_file = 'Dataset/combined_dataframe_IXIC.csv'
```

**Warning: "ICP selected 82 features"**
- ICP couldn't find invariant features → all passed
- Try: Lower `icp_alpha` or increase `icp_lookback`
- Check: Are there enough samples per environment?

**CUDA out of memory**
```python
# Reduce batch size
config.batch_size = 16
# Or reduce epochs for quick test
config.epochs = 100
```

## 📈 Interpreting Results

### Successful ICP Application
- **Dimensionality reduction**: 82 → 20-35 features (65-75% reduction)
- **RMSE**: 3-5% reduction relative to baseline (positive % indicates error decreased)
- **IC/RIC**: 5-8% improvement (positive % indicates correlation increased)
- **Interpretation**: Causally stable features identified; spurious predictors removed

### Suboptimal ICP Performance
- **Minimal reduction**: >60 features retained
  - **Diagnosis**: Invariance threshold too relaxed
  - **Action**: Decrease `icp_alpha` to 0.01 for stricter testing
- **Performance degradation**: RMSE/IC/RIC worse than baseline
  - **Diagnosis**: Over-pruning or temporal leakage in environment construction
  - **Action**: Increase `icp_min_features` or verify train-only environment labels

## 🎯 Next Steps After Results

1. **Review selected features**
   - Check console: "Selected feature indices: [2, 5, 8, ...]"
   - Map back to column names in CSV
   - Interpret: Which indicators are causally stable?

2. **Fine-tune**
   - Adjust `icp_alpha` based on feature counts
   - Try different `icp_env_bins` (2 or 3)
   - Experiment with `icp_lookback` (10-30)

3. **Production use**
   - Save best config to `paper_config.py`
   - Document selected features
   - Retrain with full dataset if needed

## 📚 Documentation

- **Full details**: `README.md`
- **Implementation**: `ICP_IMPLEMENTATION_SUMMARY.md`
- **Code**: `utils/causal_icp.py`, `run_icp_experiments.py`

