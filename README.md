## Partial Conjunction Conformal Selection
This repository is the official implementation of Partial Conjunction Conformal Selection (PCCS) at ICLR 2027.

PCCS selects test samples whose multivariate response satisfies an *r-out-of-d* rule: at least `r` of the `d` outcomes fall in the target region. Selection uses conformal p-values and the Benjamini-Hochberg procedure, so the false discovery rate is controlled at a chosen level `q` in finite samples.


## Usage
Install the dependencies:
```
pip install -r requirements.txt
```

Reproduce the Table 1 experiment (500 random seeds):
```
python main.py 1 500 1000 1000 1000 1 1 0 5 10 1 single 0.3 0.3 0.3
```

The positional arguments are, in order:

| Argument | Meaning |
| --- | --- |
| `beginseed`, `endseed` | Range of random seeds |
| `ntrain`, `ncalib`, `ntest` | Training, calibration and test set sizes |
| `modelid` | Predictor (`1` = linear regression) |
| `setting` | Data-generating setting |
| `shape` | Shape label recorded in the output file name |
| `y_dim` | Number of outcomes `d` (one of 2, 5, 10, 30, 50) |
| `x_dim` | Number of covariates |
| `u` | Conjunction threshold `r` |
| `case` | Case label recorded in the output file name |
| `target_q` | Target rate used to set the region boundary |
| `q` | Nominal FDR level |
| `covar` | Covariance parameter of the generated data |

Per-seed FDP and power are written as a CSV file to `results/`.

The PCCS procedure is in `algorithm/pccs.py`. The data generator is in `dataset/dataset.py`.


## Citation
If you find this useful in your research, please consider citing:
```
@inproceedings{gao2027partial,
  title={Partial Conjunction Conformal Selection},
  author={Gao, Hongfu and Zhang, Shaolei and Jing, Bingyi and Wei, Hongxin and Zhou, Wang},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```
