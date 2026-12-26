# How much noise can a digit classifier handle?

A reproducible stress test for optical character recognition. Train logistic regression once on clean 8×8 images from scikit-learn’s bundled UCI Digits dataset. Hold out 25% with stratified sampling. Reuse the same Gaussian noise pattern at increasing strengths to isolate the effect of amplitude. Intensities are clipped to [0, 1].

Run `python -m pip install -r requirements.txt` and `python audit.py` in a Python 3.11 environment. For tests, install pytest and run `python -m pytest`.

## Measured results

Test samples: 450. Majority baseline: 10.2%

| Noise σ | Accuracy | Most frequent error (count) |
|---|---|---|
| 0 | 96.2% | 8 → 1 (4) |
| 0.1 | 95.8% | 8 → 1 (4) |
| 0.2 | 91.8% | 8 → 1 (5) |
| 0.3 | 86.9% | 8 → 1 (5) |
| 0.4 | 80.0% | 8 → 1 (6) |

The arrow runs from true label to prediction. These results describe a single split and synthetic noise. A useful follow-up would compare blur and noise across multiple seeds before choosing a preprocessing method.

## Data and implementation credits

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Dataset license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[scikit-learn’s load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) supplies the original UCI test subset. This experiment splits that subset again, scales pixel values by 1/16 and adds synthetic Gaussian noise with NumPy. Results are specific to this split and cannot be compared directly with the original UCI benchmark. No digit images are redistributed here.

The experiment, tests and documentation were prepared with ChatGPT. The classifier, data split and metrics come from scikit-learn.
