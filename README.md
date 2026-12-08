# PK modeling

Predict human pharmacokinetic (PK) parameters from molecular structure, then derive clearance and draw illustrative concentration-time curves.

Early in drug discovery, human PK is hard to know before a compound reaches the clinic. This project asks how far a model trained on public data can get from structure alone, evaluated on structurally new molecules.

## What it does

1. Predicts human **half-life (t1/2)** and **volume of distribution (VDss)** from structure, each with its own model.
2. Derives **clearance** from the two predictions instead of training it as a separate target:

CL = 0.693 x VDss / t1/2

3. Draws illustrative **one-compartment IV bolus** curves, C(t) = Dose / V x exp(-0.693 t / t1/2), from observed and from predicted parameters.

This is a PK parameter prediction project. It does not fit ODE models or any pharmacodynamic (PD) response.

## Data

Therapeutics Data Commons (TDC) ADME datasets `Half_Life_Obach` (667 rows) and `VDss_Lombardo` (1,130 rows). Units are assumed to be hours (t1/2) and L/kg (VDss); verify against the TDC documentation before relying on absolute values.

Cleaning (RDKit): keep the largest fragment (removes counter-ions), neutralize charges, drop molecules with fewer than 5 heavy atoms (lithium carbonate and cyanamide), and merge duplicates by median. This leaves 666 half-life and 1,129 VDss molecules. The two datasets are matched on the first 14 characters of the InChIKey, giving **641 molecules** with both values, used to derive CL.

Extreme CL values are kept because they reflect real pharmacology (prodrugs with very short apparent half-lives, drugs with half-lives of hundreds of hours).

## Methods

- Features: Morgan fingerprint (radius 2, 2,048 bits) plus 11 descriptors (MolWt, LogP, TPSA, H-bond donors and acceptors, rotatable bonds, Fsp3, aromatic rings, acid count, base count, formal charge).
- Targets on a log10 scale.
- Models: random forest (300 trees), PyTorch MLP, and a graph neural network written from scratch in PyTorch (atom features, message passing, mean pooling; no bond features).
- Split: Bemis-Murcko scaffold split, so test molecules have scaffolds not seen in training.
- Leakage control: for the derived-CL evaluation, the 129 final test molecules are removed from both training sets by skeleton key. MLP and GNN hyperparameters were chosen on a validation split only, never on the test molecules.
- Metrics: RMSE and R2 on log10 values, fraction within 2-fold and 3-fold of the observed value, and a mean-guess baseline.

## Results

### Single-quantity models (scaffold split of each dataset)

| Target | Model | RMSE (log10) | R2 | Within 2-fold |
|---|---|---|---|---|
| Half-life (test n=134) | Mean guess | 0.647 | -0.003 | 32.8% |
| | RF, fingerprint | 0.612 | 0.103 | 44.0% |
| | RF, fingerprint + descriptors | 0.558 | 0.255 | 46.3% |
| VDss (test n=226) | Mean guess | 0.689 | 0.000 | 27.9% |
| | RF, fingerprint | 0.526 | 0.417 | 50.0% |
| | RF, fingerprint + descriptors | 0.454 | 0.566 | 58.0% |

Adding descriptors helped both targets, most clearly VDss (R2 0.42 to 0.57). For VDss the most important descriptors were acid count, base count and LogP, which fits the known link between ionization, lipophilicity and tissue distribution.

### Final test molecules (n=129, unseen by every model)

RMSE / R2 on log10 values. Neural networks are the mean of 3 seeds.

| Model | Half-life | VDss | Derived CL |
|---|---|---|---|
| Mean guess | - | - | 0.678 / 0.000 |
| RF, fingerprint only | - | - | 0.622 / 0.158 |
| RF, fingerprint + descriptors | 0.521 / 0.256 | 0.458 / 0.464 | **0.580 / 0.267** |
| MLP (tuned) | 0.554 / 0.158 | 0.451 / 0.480 | 0.611 / 0.187 |
| GNN, graph only (default) | 0.512 / 0.281 | 0.457 / 0.468 | 0.583 / 0.260 |
| GNN, graph only (3 settings searched) | 0.526 / 0.240 | 0.457 / 0.468 | 0.591 / 0.240 |

The random forest with descriptors gave the best derived CL (49.6% within 2-fold, 62.8% within 3-fold). The graph-only GNN, which sees no descriptors, was about on par with it, and the MLP did not beat the random forest. Differences of a few hundredths in R2 are within noise (see Limitations).

![Feature importance](figures/feature_importance.png)
![Illustrative PK curves](figures/pk_curves.png)

## Limitations

- One scaffold split and small test sets, so small differences between models are not reliable. Repeated splits would be needed to rank them.
- Derived CL is only modestly better than the mean-guess baseline; errors in the two predicted quantities compound.
- Prodrugs (for example artesunate) are predicted poorly because the measured half-life belongs to the active metabolite.
- The GNN has no bond features, and its tuning was limited to 3 settings.
- The curves are illustrative: they assume a one-compartment IV bolus and a nominal 1 mg/kg dose.

## Reproduce

```
pip install rdkit fuzzywuzzy
pip install PyTDC --no-deps
pip install scikit-learn torch pandas numpy matplotlib
```

Open `pk_informed_ml.ipynb` (designed for Google Colab) and run all cells top to bottom. Figures are saved to `figures/`.

## Next steps

- Repeated scaffold splits with confidence intervals.
- Bond features and further tuning for the GNN.
- Fit an ODE-based PK/PD model to a small dataset (for example warfarin) to add the dynamic modeling this project does not cover.

## Data source

Therapeutics Data Commons, ADME group (Half_Life_Obach, VDss_Lombardo). See https://tdcommons.ai for the original citations and license.
