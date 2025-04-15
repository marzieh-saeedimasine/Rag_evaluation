import numpy as np
from scipy.stats import binom, norm
from scipy.optimize import brentq
from tqdm import tqdm

def binomial_iid(N, alpha, muhat):
    """Calculate binomial confidence intervals using inverse tail probabilities."""
    def invert_upper_tail(mu): return binom.cdf(N * muhat, N, mu) - (alpha / 2)
    def invert_lower_tail(mu): return binom.cdf(N * muhat, N, mu) - (1 - alpha / 2)
    
    u = brentq(invert_upper_tail, 0, 1)
    l = brentq(invert_lower_tail, 0, 1)
    return np.array([l, u])

def pp_mean_iid_asymptotic(Y_labeled, Yhat_labeled, Yhat_unlabeled, alpha):
    """Calculate prediction-powered inference (PPI) confidence intervals."""
    n = Y_labeled.shape[0]
    N = Yhat_unlabeled.shape[0]

    tildethetaf = Yhat_unlabeled.mean()  # Mean prediction on unlabeled data
    rechat = (Yhat_labeled - Y_labeled).mean()  # Bias correction term
    thetahatPP = tildethetaf - rechat  # Adjusted estimate

    sigmaftilde = np.std(Yhat_unlabeled)  # Variance of unlabeled predictions
    sigmarec = np.std(Yhat_labeled - Y_labeled)  # Variance of residuals

    # Compute confidence interval half-width
    hw = norm.ppf(1 - alpha / 2) * np.sqrt((sigmaftilde ** 2 / N) + (sigmarec ** 2 / n))

    return [thetahatPP - hw, thetahatPP + hw]

def calculate_ppi(Y_labeled: np.ndarray, Yhat_labeled: np.ndarray, 
                  Yhat_unlabeled: np.ndarray, alpha: float, num_trials: int) -> tuple:
    """
    Calculate prediction-powered inference (PPI) and classical inference intervals.

    Parameters:
    Y_labeled (np.ndarray): Labeled ground truth values.
    Yhat_labeled (np.ndarray): Predictions for the labeled data.
    Yhat_unlabeled (np.ndarray): Predictions for the unlabeled data.
    alpha (float): Significance level for the confidence intervals.
    num_trials (int): Number of trials to run for the inference.

    Returns:
    tuple: 
        - Average PPI confidence interval
        - Average classical confidence interval
        - Imputed-only confidence interval
    """
    
    n_max = Y_labeled.shape[0]
    ns = np.linspace(0, n_max, 20).astype(int)

    # Imputed-only estimate
    imputed_estimate = (Yhat_labeled.sum() + Yhat_unlabeled.sum()) / (Yhat_labeled.shape[0] + Yhat_unlabeled.shape[0])

    # Initialize arrays to store confidence intervals
    ci = np.zeros((num_trials, ns.shape[0], 2))
    ci_classical = np.zeros((num_trials, ns.shape[0], 2))

    # Run prediction-powered inference and classical inference for different values of n
    for j in tqdm(range(num_trials), desc="Trials"):
        for i, n in enumerate(ns):
            rand_idx = np.random.permutation(Y_labeled.shape[0])
            f = Yhat_labeled.astype(float)[rand_idx[:n]]
            y = Y_labeled.astype(float)[rand_idx[:n]]
            output = pp_mean_iid_asymptotic(y, f, Yhat_unlabeled, alpha)
            ci[j, i, :] = output
            
            # Classical interval
            try:
                if n == 0:
                    ci_classical[j, i, :] = [0, 0]
                else:
                    ci_classical[j, i, :] = binomial_iid(n, alpha, y.mean())
            except:
                avg_ci_classical = None

    avg_ci = ci.mean(axis=0)[-1]

    try:
        ci_imputed = binomial_iid(Yhat_unlabeled.shape[0], alpha, imputed_estimate)
    except:
        ci_imputed = None
    try:
        avg_ci_classical = ci_classical.mean(axis=0)[-1]
    except:
        avg_ci_classical = None

    return avg_ci, avg_ci_classical, ci_imputed



def predict_with_ppi(Yhat_new, Yhat_labeled, Y_labeled, Yhat_unlabeled, alpha=0.05):
    """
    Apply PPI confidence intervals to new model predictions.
    
    Parameters:
    - Yhat_new (np.ndarray): New predictions from the model.
    - Yhat_labeled (np.ndarray): Predictions for the labeled data.
    - Y_labeled (np.ndarray): True labels of the labeled data.
    - Yhat_unlabeled (np.ndarray): Predictions for the unlabeled data.
    - alpha (float): Significance level (e.g., 0.05 for a 95% confidence interval).
    
    Returns:
    - Adjusted predictions with confidence intervals.
    """
    # Step 1: Compute bias correction
    bias_correction = np.mean(Yhat_labeled - Y_labeled)
    
    # Step 2: Apply bias correction to new predictions
    Yhat_corrected = Yhat_new - bias_correction
    
    # Step 3: Compute PPI confidence intervals
    lower_bound, upper_bound = pp_mean_iid_asymptotic(Y_labeled, Yhat_labeled, Yhat_unlabeled, alpha)
    
    return Yhat_corrected, lower_bound, upper_bound
