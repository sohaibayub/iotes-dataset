# IoTES encryption dataset and model training

This folder holds the dataset and the training script for the paper
"Development of Device-Based Encryption Selection Machine Learning Model for Internet of Things".

## Contents

| File | Description |
|---|---|
| `iotes_encryption_dataset.csv` | 12,426 profiled encryption runs (one row per run) |
| `train_models.py` | Trains and evaluates the classification and regression models |
| `results/` | Result files written by the script |
| `requirements.txt` | Python packages needed by the script |

## Dataset

Each row is one execution of the `encrypt` function of an algorithm on a physical board.
The runs cover 28 algorithms, three single-board computers, the supported key sizes of each algorithm,
and five message sizes (2, 4, 8, 16, and 32 bytes).

| Device label | Board | Rows |
|---|---|---|
| `Raspberry_Pi` | Raspberry Pi 3 Model B | 4166 |
| `Pockect` | Pocket Beagle | 4160 |
| `Pi_Zero` | Raspberry Pi Zero W | 4100 |

RC2, RC4, and TWINE appear under the names of their Python libraries (`ARC2`, `ARC4`, and `XTWINE`).

### Columns

| Column | Meaning |
|---|---|
| `DEVICE` | Board label (see the table above) |
| `TYPE` | Symmetric, Asymmetric, or Lightweight |
| `ALGORITHM` | Algorithm name |
| `FUNCTIONALITY` | DATA ENCRYPTION or DIGITAL SIGNATURE |
| `CIPHER TYPE` | block, stream, or na (asymmetric algorithms) |
| `KEY SIZE`, `BLOCK SIZE` | Algorithm parameters as set in the test framework (0 where not applicable) |
| `MESSAGE SIZE` | Message size in bytes |
| `FUNCTION` | Profiled function (always `encrypt` in this file) |
| `CPU COUNT` | Number of CPU cores of the board |
| `START TIME`, `STOP TIME` | Clock readings at the start and end of the run (minutes and seconds) |
| `DURATION (SEC)` | Elapsed time of the run in seconds |
| `SYS CPU USER`, `SYS CPU SYS` | System-wide CPU user and system time during the run |
| `PROC CPU USER`, `PROC CPU SYS` | CPU user and system time of the process |
| `PROC/STAT CPU USAGE (%)` | CPU usage of the process from /proc/stat |
| `PID PROC` | Process ID |
| `CPU SYSTEM TIME`, `CPU USER TIME` | CPU system and user time of the profiled function in seconds |
| `CPU TOTAL TIME` | Sum of CPU system and user time |
| `CPU WALL TIME` | Wall-clock time of the profiled function in seconds |
| `CPU%` | 100 x `CPU TOTAL TIME` / `DURATION (SEC)` |
| `PERFORMANCE` | 1 / `CPU TOTAL TIME` |
| `MEM RSS (%)`, `MEM VMS (%)`, `MEM SHARED (%)`, `MEM USS (%)` | Memory shares of the process |
| `MEM TOTAL (MB)` | Total memory of the board (the values are in kB) |
| `MEM USAGE (%)` | Memory in use on the board during the run |
| `TOTAL_CPU_MAX (MHZ)` | Maximum CPU frequency reported by the operating system |
| `PS MEM_USAGE %`, `PS MEM_VSZ (KB)`, `PS MEM_RSS (KB)`, `PS MEM_TOTAL (KB)` | Memory readings from the `ps` utility |
| `PS TEMP (C)` | CPU temperature in degrees Celsius (not available on the Pocket Beagle) |
| `CPU MODEL NAME`, `CPU ARCHITECTURE` | Processor model and architecture |

## Reproducing the results

```
pip install -r requirements.txt
python train_models.py iotes_encryption_dataset.csv
```

The script takes a few minutes and writes six files to `results/`:

- `classification_results.csv`: train, test, cross-validation, and grouped-split scores of the five classifiers
- `confusion_pairs.csv`: the misclassified algorithm pairs of the gradient boosting classifier
- `regression_results.csv`: scores of the six regressors for elapsed time, CPU usage, memory usage, and performance
- `regression_grouped_results.csv`: scores of the tree-based regressors when whole configurations are withheld from training
- `regression_device_holdout_results.csv`: scores of gradient boosting and XGBoost when one device is withheld and the device name is not used as a feature
- `duration_split_results.csv`: scores of the short-run and long-run elapsed time models

The results in the paper were produced with Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, and XGBoost 3.4.1.
The random seed is fixed in the script. Other library versions can give slightly different numbers.

## Related publications

- M. Saleh, N. Z. Jhanjhi, A. Abdullah, and R. Saher, "IoTES (a machine learning model) design dependent encryption selection for IoT devices," 2022 24th International Conference on Advanced Communication Technology (ICACT), pp. 239-246. https://doi.org/10.23919/ICACT53585.2022.9728960
- M. Saleh, N. Z. Jhanjhi, A. Abdullah, and R. Saher, "Message security level integration with IoTES: A design dependent encryption selection model for IoT devices," International Journal of Computer Science and Network Security, vol. 22, no. 8, pp. 328-342, 2022. https://doi.org/10.22937/IJCSNS.2022.22.8.41

## License

The code is released under the MIT License (see `LICENSE`). The dataset and the result files are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0).
