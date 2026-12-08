"""
Optuna search for the design of a 1D CNN (NeuralInterface-style multi-head model).

WHAT THIS FILE GIVES YOU
  - A *configurable* model whose depth / width / kernels / head are driven by a config dict.
  - A search space (suggest_config) that turns an Optuna `trial` into that config.
  - The study setup, runner, pruning hooks, an optional parameter budget, and result saving.

WHAT YOU ADD
  - The body of `evaluate_design(model, config, trial)`. It must TRAIN the model and
    RETURN a single float (e.g. validation accuracy or F1). See its docstring for the contract.

Run:  python optuna_cnn1d_search.py
"""

import optuna
import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Fixed problem dimensions (set by your data / task, NOT searched)
# ----------------------------------------------------------------------
NUM_CHANNELS = 64     # input channels  (your numChannels)
CLASSES      = 4      # number of output heads (your classes)
WINLEN       = 120    # input window length (your winlen)

# ----------------------------------------------------------------------
# Search settings
# ----------------------------------------------------------------------
N_TRIALS   = 50
SEED       = 42
DIRECTION  = "maximize"        # "maximize" for accuracy/F1, "minimize" for a loss
MAX_PARAMS = None              # e.g. 3_000_000 to discard models above a budget; None = no limit

ACTIVATIONS = {"relu": nn.ReLU, "elu": nn.ELU}


# ======================================================================
# 1. Configurable model -- mirrors your two-conv-per-block design, but
#    every structural choice is read from `config`.
# ======================================================================
class ConfigurableCNN1D(nn.Module):
    def __init__(self, num_channels, classes, winlen, config):
        super().__init__()
        self.classes = classes
        act = ACTIVATIONS[config["activation"]]

        # ---- convolutional feature extractor ----
        layers, in_c = [], num_channels
        for blk in config["blocks"]:
            c, k = blk["channels"], blk["kernel_size"]
            pad = k // 2  # 'same'-style padding so only pooling changes the length
            layers += [
                nn.Conv1d(in_c, c, k, padding=pad), nn.BatchNorm1d(c), act(),
                nn.Conv1d(c, c, k, padding=pad),    nn.BatchNorm1d(c), act(),
                nn.MaxPool1d(kernel_size=2),
                nn.Dropout(blk["dropout"]),
            ]
            in_c = c
        self.features = nn.Sequential(*layers)

        # ---- head pooling: 'gap' fixes the flatten dim to #channels (see note below) ----
        self.pool = nn.AdaptiveAvgPool1d(1) if config["head_pool"] == "gap" else nn.Identity()
        self.flatten = nn.Flatten()

        # ---- infer flatten dimension with a dummy forward (eval avoids BN issues) ----
        self.features.eval()
        with torch.no_grad():
            feat = self.flatten(self.pool(self.features(torch.zeros(1, num_channels, winlen))))
        self.features.train()
        n_features = feat.shape[1]

        # ---- one independent binary head per class (your structure) ----
        self.heads = nn.ModuleList()
        for _ in range(classes):
            self.heads.append(nn.Sequential(
                nn.Linear(n_features, config["head_width"]),
                act(),
                nn.Dropout(config["head_dropout"]),
                nn.Linear(config["head_width"], 1),
                nn.Sigmoid(),
            ))

    def forward(self, x):
        x = self.flatten(self.pool(self.features(x)))
        return torch.cat([head(x) for head in self.heads], dim=1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ======================================================================
# 2. Search space: trial -> config dict
#    (The per-block params make this a *conditional* space; TPE handles it.)
# ======================================================================
def suggest_config(trial):
    n_blocks = trial.suggest_int("n_blocks", 1, 4)
    blocks = []
    for i in range(n_blocks):
        blocks.append({
            "channels":    trial.suggest_categorical(f"channels_{i}", [32, 64, 128, 256]),
            "kernel_size": trial.suggest_categorical(f"kernel_{i}", [3, 5, 7]),
            "dropout":     trial.suggest_float(f"conv_dropout_{i}", 0.1, 0.6),
        })

    return {
        "blocks":       blocks,
        "activation":   trial.suggest_categorical("activation", ["relu", "elu"]),
        "head_pool":    trial.suggest_categorical("head_pool", ["flatten", "gap"]),
        "head_width":   trial.suggest_categorical("head_width", [64, 128, 256, 512]),
        "head_dropout": trial.suggest_float("head_dropout", 0.1, 0.6),

        # --- training hyperparameters: read these inside evaluate_design ---
        "lr":           trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size":   trial.suggest_categorical("batch_size", [32, 64, 128]),
        "optimizer":    trial.suggest_categorical("optimizer", ["adam", "adamw", "sgd"]),
    }


def config_from_params(params):
    """Rebuild a config dict from a flat best_params dict (for re-creating the winner)."""
    blocks = [{
        "channels":    params[f"channels_{i}"],
        "kernel_size": params[f"kernel_{i}"],
        "dropout":     params[f"conv_dropout_{i}"],
    } for i in range(params["n_blocks"])]
    return {
        "blocks": blocks,
        "activation": params["activation"], "head_pool": params["head_pool"],
        "head_width": params["head_width"], "head_dropout": params["head_dropout"],
        "lr": params["lr"], "weight_decay": params["weight_decay"],
        "batch_size": params["batch_size"], "optimizer": params["optimizer"],
    }


# ======================================================================
# 3. >>> YOU IMPLEMENT THIS <<<
# ======================================================================
def evaluate_design(model, config, trial):
    """
    Train `model` and return ONE float for Optuna to optimize.

    Contract
    --------
    - Return a metric consistent with DIRECTION at the top of this file:
        DIRECTION = "maximize"  -> return accuracy / F1 / AUROC (higher = better)
        DIRECTION = "minimize"  -> return a loss            (lower  = better)
    - `config` holds the training hyperparameters: config["lr"], ["weight_decay"],
      ["batch_size"], ["optimizer"] -- use them when you build your optimizer/loader.
    - Move the model to your device yourself, e.g. model.to("cuda").

    Optional but recommended: pruning (kills hopeless trials early).
    Inside your epoch loop, after computing a validation score:

        trial.report(val_score, step=epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
    """
    raise NotImplementedError(
        "Implement evaluate_design: train `model` using config and return a float metric."
    )


# ======================================================================
# 4. Objective
# ======================================================================
def objective(trial):
    config = suggest_config(trial)

    # Some sampled architectures may be invalid (e.g. sequence collapses); discard them.
    try:
        model = ConfigurableCNN1D(NUM_CHANNELS, CLASSES, WINLEN, config)
    except Exception:
        raise optuna.TrialPruned()

    n_params = count_parameters(model)
    trial.set_user_attr("n_params", n_params)
    if MAX_PARAMS is not None and n_params > MAX_PARAMS:
        raise optuna.TrialPruned()  # over the parameter budget

    return evaluate_design(model, config, trial)


# ======================================================================
# 5. Run the study
# ======================================================================
if __name__ == "__main__":
    torch.manual_seed(SEED)

    study = optuna.create_study(
        direction=DIRECTION,
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
        study_name="cnn1d_search",
        # storage="sqlite:///cnn1d_search.db", load_if_exists=True,  # uncomment to persist & resume
    )

    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    print("\n=== Best trial ===")
    print(f"value      : {study.best_value:.4f}")
    print(f"n_params   : {study.best_trial.user_attrs.get('n_params')}")
    print("params     :")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    study.trials_dataframe().to_csv("optuna_results.csv", index=False)
    print("\nSaved all trials to optuna_results.csv")

    # Re-create the winning model (untrained) for a final full-length training run:
    best_config = config_from_params(study.best_params)
    best_model = ConfigurableCNN1D(NUM_CHANNELS, CLASSES, WINLEN, best_config)
    print(f"Rebuilt best model with {count_parameters(best_model):,} parameters.")
