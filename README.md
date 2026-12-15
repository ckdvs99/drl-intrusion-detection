# Enhancing Intrusion Detection Systems using Deep Reinforcement Learning

Course project for CAP 6619 Deep Learning (Fall 2023). The paper surveys deep
reinforcement learning (DRL) for intrusion detection and reports an experiment
that uses automated model search to build a network-intrusion classifier on the
NSL-KDD dataset.

This was coursework for Florida Atlantic University's MS in Artificial
Intelligence.

## Problem

Signature-based intrusion detection systems (IDS) miss novel attacks, and
anomaly-based systems produce many false positives. The paper asks how DRL and
automated machine learning can make an IDS adapt to changing traffic, and what
it costs in compute to do so.

## Method

- **Data:** NSL-KDD (`KDDTrain+` / `KDDTest+`), binary labels: normal vs. attack.
- **Preprocessing:** one-hot encoding of `protocol_type`, `service` and `flag`,
  then standard scaling of all features.
- **Models:** the script has two modes, chosen in the `config` dictionary.
  - `conventional`: a dense feed-forward network (128-64-32 units, ReLU,
    dropout 0.5, sigmoid output) trained with Adam and binary cross-entropy.
  - `nas`: neural architecture search with AutoKeras
    `StructuredDataClassifier` (10 trials, 10 epochs each).
- **Metrics:** accuracy, precision, recall and F1 on `KDDTest+`.

A note on scope: the paper frames the IDS in reinforcement-learning terms
(state, action, reward). The code in this repository is a supervised classifier
with automated architecture search. It does not implement an RL agent or
environment.

## Results

Results are reported as TensorBoard curves in the paper and in `figures/`.

- Training accuracy reaches about 0.99 within ten epochs
  (`figures/epoch_accuracy.png`).
- Accuracy on `KDDTest+` stays between about 0.78 and 0.80 across the searched
  architectures (`figures/evaluation_accuracy_vs_iterations.png`).
- In the architecture search, the best of ten AutoKeras trials reached a
  validation accuracy of 0.996 on data held out from `KDDTrain+`
  (`paper/final-notebook-export.pdf`).

The gap between the two is the well-known difficulty of NSL-KDD: the test set
contains attack types that are absent from the training set.

## Repository layout

| Path | Contents |
|---|---|
| `src/drl_ids.py` | Data loading, preprocessing, both model modes, evaluation and plots |
| `paper/enhancing-ids-with-deep-reinforcement-learning.pdf` | The project paper |
| `paper/final-notebook-export.pdf` | Printout of the final notebook run (NAS mode with TensorBoard logging) |
| `figures/` | TensorBoard training curves, model graph, weight histograms and the search's hyperparameter view |

## How to run

1. Install the dependencies (Python 3.9 to 3.11; AutoKeras 1.x needs
   TensorFlow 2.x):

   ```bash
   pip install -r requirements.txt
   ```

2. Download NSL-KDD from the Canadian Institute for Cybersecurity
   (<https://www.unb.ca/cic/datasets/nsl.html>) and place `KDDTrain+.ARFF` and
   `KDDTest+.ARFF` in the directory you run the script from. The dataset is
   not included in this repository.

3. Set `model_type` in the `config` dictionary to `conventional` or `nas`, then:

   ```bash
   python src/drl_ids.py
   ```

## Known issues

`src/drl_ids.py` is the last script revision that was committed during the
course. The final run was made from a notebook, which survives only as the
printout in `paper/final-notebook-export.pdf`. Compared with that printout the
script has three differences that stop it from running unchanged:

- It reads the label from a column named `label`; the ARFF files name it
  `class`.
- The `conventional` branch reads `config['epochs']`; the value lives at
  `config['conventional']['epochs']`.
- `evaluate_model` passes sigmoid probabilities to the scikit-learn metrics
  without thresholding them.

## License

MIT. See `LICENSE`. The NSL-KDD dataset is distributed separately under its own
terms.
