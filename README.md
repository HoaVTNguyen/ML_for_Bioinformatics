# Effect of convolutional kernel dimensionality on CNN-based neural drive estimation from HD-sEMG

Code, trained models and result data for the final project of Machine Learning for Bioinformatics (UCF, Fall 2026).

We trained matched 1D (temporal), 2D (spatial) and 3D (spatiotemporal) CNNs to estimate the neural drive to a muscle from high-density surface EMG (HD-sEMG). The training target is the cumulative spike train obtained by blind source separation (BSS). The models were trained on the vastus lateralis and vastus medialis of five participants in two sessions with a leave-one-session-muscle-out cross-validation (4 folds x 3 runs). They were then applied without retraining to unseen participants at 10, 30 and 50% MVC (evaluation set A, gastrocnemius medialis) and to three unseen calf muscles at 30% MVC (evaluation set B, GM, GL and SOL). A classical sEMG RMS envelope serves as the non-learned baseline.

## Repository layout

```
.
|-- neural_interface_train_model_loocv_v1.py   LOOCV training of the 1D, 2D and 3D CNNs
|-- neural_drive_decoder.py                    model definitions (NeuralInterface_1D, _2D, _3D)
|-- decoder_trainer.py                         training and validation loop
|-- decoder_trainer_tools.py                   dataset class, early stopping, checkpoints, inference and metrics
|-- dataset_preparer.py                        data loading, CST encoding and input reshaping
|-- utils.py                                   logging helpers
|-- optuna_cnn1d_search.py                     hyperparameter search for the 1D CNN
|-- inference_loocv.py                         applies trained models to evaluation sets A and B
|-- summarize_evaluation.py                    per-file and per-condition evaluation metrics
|-- rms_baseline.py                            sEMG RMS envelope baseline
|-- benchmark_inference.py                     inference latency per window (CPU and GPU)
|-- recompute_loocv_metrics.py                 recomputes LOOCV test metrics from per-file prediction CSVs
|-- make_report_figures.py                     report Figures 1 to 3
|-- make_extra_figures.py                      accuracy vs cost and motor unit count vs accuracy figures
|-- environment.yml                            conda environment
`-- results
    |-- models          trained weights (.pth), one per fold and run, per architecture
    |   |-- cnn1d
    |   |-- cnn2d
    |   `-- cnn3d
    |-- figures         figures used in the report (PDF and PNG)
    `-- data
        |-- loocv               held-out test metrics per file (R, nRMSE, F1, accuracy)
        |-- evaluation          metrics per segment on sets A and B, and per-condition summaries
        |-- baseline            RMS envelope metrics per segment
        |-- model_summaries     torchinfo summaries (parameters, multiply-accumulate operations)
        `-- inference_latency.csv
```

Model files are named `CNN-<1D|2D|3D>_LOOCV_Fold-<f>_Run-<r>_model.pth`. Fold 1 tests on session 2 VM, fold 2 on session 2 VL, fold 3 on session 1 VM and fold 4 on session 1 VL.

## Data

The HD-sEMG dataset is public on Figshare: Fu, J., Wen, Y. and Huang, H. (2026), doi:10.6084/m9.figshare.30392995.v2 (CC BY 4.0). Download it and place the training recordings in `Train/` and the evaluation recordings in `Evaluation/` next to the scripts. The raw data are not included in this repository.

## Setup

```
conda env create -f environment.yml
conda activate nmi
```

Training used one NVIDIA GeForce RTX 4070 SUPER. Seed 42.

## Reproducing the results

1. Training. In `neural_interface_train_model_loocv_v1.py`, set `modelTypes` to the architectures to train (for example `["1D", "2D", "3D"]`) and run it. Results are written to `results/LOOCV_v1Model_CNN<1D|2D|3D>/`, including `overall_train_result.csv` with the held-out test metrics.
2. Evaluation on sets A and B. Run `inference_loocv.py` once per architecture, for example
   `python inference_loocv.py --inference_name eval_2d --train_result_dir results/LOOCV_v1Model_CNN2D`.
3. Summary metrics. Run `summarize_evaluation.py` on the inference output folder of each architecture. It writes `evaluation_metrics_per_file.csv` and the cross-intensity and cross-muscle summaries.
4. Baseline. `python rms_baseline.py Evaluation/*.pkl` computes the RMS envelope metrics for every evaluation segment.
5. Latency. `python benchmark_inference.py` times single-window inference on CPU and GPU.
6. Figures. `NMI_PROJECT=. python make_report_figures.py` and `NMI_PROJECT=. python make_extra_figures.py`. The figure scripts read the output layout written by steps 1 to 4 (`results/LOOCV_v1Model_CNN*/` and `results/summary/`).

## Main results

| Model | LOOCV R | LOOCV F1 | Sets A and B R | Sets A and B nRMSE | MACs per window |
|---|---|---|---|---|---|
| RMS envelope | | | 0.961 | 0.134 | about 2.6 k |
| 1D CNN | 0.986 | 0.736 | 0.976 | 0.073 | 4.3 M |
| 2D CNN | 0.987 | 0.755 | 0.977 | 0.071 | 15.5 M |
| 3D CNN | 0.985 | 0.745 | 0.976 | 0.086 | 1.32 G |

The 2D CNN was slightly but consistently better than the 1D CNN in spike counting and across muscles. The 3D CNN was not more accurate than the 2D CNN at about 85 times its computation. See the final report for the full analysis.
