"""
run_experiments.py
Gradient Descent experiments on D3.csv
- Univariate models for x1, x2, x3 (separately)
- Multivariate model with mean-normalization
- Learning rates tested: [0.1, 0.07, 0.05, 0.03, 0.02, 0.01]
- Prints models, costs, iterations, and predictions for specified points.

Usage:
    python run_experiments.py
or paste into a Jupyter notebook cell and run.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os

DATA_PATH = "C:/Users/rsdas/Downloads/D3.csv" 
LRS = [0.1, 0.07, 0.05, 0.03, 0.02, 0.01]
UNIV_MAX_ITERS = 5000
MULTI_MAX_ITERS = 10000
TOL = 1e-12
SAVE_PLOTS = True
SAVE_PDFS = False  
OUT_DIR = "gd_results"
os.makedirs(OUT_DIR, exist_ok=True)

PRED_POINTS = [(1,1,1), (2,0,4), (3,2,1)]

def load_data(path):
    df = pd.read_csv(path, header=0)
    expected = {'X1','X2','X3','Y'}
    if not expected.issubset(set(df.columns)):
        df = pd.read_csv(path, header=None)
        df.columns = ['x1','x2','x3','y']
    else:
        df = df.rename(columns={'X1':'x1','X2':'x2','X3':'x3','Y':'y'})
    return df

def compute_cost(X, y, theta):
    m = len(y)
    preds = X.dot(theta)
    return (1.0/(2*m)) * np.sum((preds - y)**2)

def gradient_descent(X, y, alpha, num_iters=1000, tol=1e-12, verbose=False):
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    m, n = X.shape
    theta = np.zeros(n, dtype=float)
    J_hist = []
    for i in range(num_iters):
        preds = X.dot(theta)
        error = preds - y
        grad = (1.0/m) * (X.T.dot(error))
        theta = theta - alpha * grad
        J = (1.0/(2*m)) * np.sum(error**2)
        J_hist.append(J)
        if i > 0 and abs(J_hist[-2] - J_hist[-1]) < tol:
            if verbose:
                print(f"converged at iter {i+1} (alpha={alpha})")
            break
    return theta, np.array(J_hist), i+1

def plot_scatter_and_fit(x, y, theta, title, fname=None):
    plt.figure(figsize=(6.5,4.5))
    plt.scatter(x, y, label='data', s=20)
    xs = np.linspace(np.min(x), np.max(x), 200)
    ys = theta[0] + theta[1]*xs
    plt.plot(xs, ys, label='fit', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if fname: plt.savefig(fname)
    plt.show()
    plt.close()

def plot_loss(J_hist, title, fname=None):
    plt.figure(figsize=(6.5,4.5))
    plt.plot(np.arange(1, len(J_hist)+1), J_hist, linewidth=1.5)
    plt.xlabel('Iteration')
    plt.ylabel('Cost J')
    plt.title(title)
    plt.tight_layout()
    if fname: plt.savefig(fname)
    plt.show()
    plt.close()

def main():
    df = load_data(DATA_PATH)
    m = len(df)
    print(f"Loaded {m} rows from {DATA_PATH}. Columns: {list(df.columns)}")

    uni_results = {}
    for col in ['x1','x2','x3']:
        x = df[col].values.reshape(-1,1).astype(float)
        y = df['y'].values.astype(float)
        X_with_bias = np.hstack([np.ones((m,1)), x]) 
        best = None
        print(f"\nTraining univariate model for {col}:")
        for alpha in LRS:
            theta, J_hist, iters = gradient_descent(X_with_bias, y, alpha,
                                                   num_iters=UNIV_MAX_ITERS, tol=TOL)
            final_J = J_hist[-1]
            print(f"  alpha={alpha:0.2f} -> final cost={final_J:.6e}, iters={iters}")
            if best is None or final_J < best['final_cost']:
                best = {'alpha':alpha, 'theta':theta, 'J_hist':J_hist, 'iters':iters, 'final_cost':final_J}
        uni_results[col] = best

        theta = best['theta']
        if SAVE_PLOTS:
            fname_fit = os.path.join(OUT_DIR, f"{col}_fit_alpha{best['alpha']}.png")
            fname_loss = os.path.join(OUT_DIR, f"{col}_loss_alpha{best['alpha']}.png")
        else:
            fname_fit = fname_loss = None
        plot_scatter_and_fit(x.ravel(), y, theta,
                             f"{col} vs y (best alpha={best['alpha']})", fname_fit)
        plot_loss(best['J_hist'], f"Loss curve for {col} (alpha={best['alpha']})", fname_loss)

    best_var, best_info = min(uni_results.items(), key=lambda kv: kv[1]['final_cost'])
    print("\nUnivariate best explanatory variable:", best_var)
    for col in ['x1','x2','x3']:
        r = uni_results[col]
        print(f" {col}: alpha={r['alpha']}, theta={r['theta']}, final_cost={r['final_cost']:.6e}, iters={r['iters']}")

    X_multi = df[['x1','x2','x3']].values.astype(float)
    y_multi = df['y'].values.astype(float)

    mu = X_multi.mean(axis=0)
    sigma = X_multi.std(axis=0, ddof=0)
    sigma[sigma == 0] = 1.0
    X_norm = (X_multi - mu) / sigma
    X_multi_with_bias = np.hstack([np.ones((m,1)), X_norm]) 

    multi_results = {}
    print("\nTraining multivariate models (mean-normalized features):")
    for alpha in LRS:
        theta, J_hist, iters = gradient_descent(X_multi_with_bias, y_multi, alpha,
                                               num_iters=MULTI_MAX_ITERS, tol=TOL)
        multi_results[alpha] = {'theta':theta, 'J_hist':J_hist, 'iters':iters, 'final_cost':J_hist[-1]}
        print(f"  alpha={alpha:0.2f} -> final cost={J_hist[-1]:.6e}, iters={iters}")

    best_alpha_multi = min(multi_results.items(), key=lambda kv: kv[1]['final_cost'])[0]
    best_multi = multi_results[best_alpha_multi]
    print(f"\nBest multivariate alpha: {best_alpha_multi}")
    print("theta (on normalized features):", best_multi['theta'])
    print("final cost:", best_multi['final_cost'], "iters:", best_multi['iters'])

    theta_norm = best_multi['theta'] 
    slopes_norm = theta_norm[1:]
    slopes_raw = slopes_norm / sigma
    intercept_raw = theta_norm[0] - np.sum(slopes_norm * (mu / sigma))
    theta_raw = np.hstack([intercept_raw, slopes_raw])
    print("\nEquivalent raw-coefficient model (y = intercept + slope1*x1 + slope2*x2 + slope3*x3):")
    print(" intercept =", intercept_raw)
    print(" slopes  =", slopes_raw)
    print(" raw-theta vector:", theta_raw)

    if SAVE_PLOTS:
        fname = os.path.join(OUT_DIR, f"multivariate_loss_alpha{best_alpha_multi}.png")
    else:
        fname = None
    plot_loss(best_multi['J_hist'], f"Multivariate loss (best alpha={best_alpha_multi})", fname)

    def predict_multivariate_raw(pt):   
        raw = np.array(pt, dtype=float)
        norm = (raw - mu) / sigma
        x_with_bias = np.hstack([1.0, norm])
        return float(x_with_bias.dot(theta_norm))

    print("\nPredictions (multivariate model):")
    for pt in PRED_POINTS:
        pred = predict_multivariate_raw(pt)
        print(f" {pt} -> y_pred = {pred:.6f}")

    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write("Univariate results:\n")
        for col in ['x1','x2','x3']:
            r = uni_results[col]
            f.write(f"{col}: alpha={r['alpha']}, theta={r['theta'].tolist()}, final_cost={r['final_cost']:.6e}, iters={r['iters']}\n")
        f.write("\nMultivariate (normalized) theta:\n")
        f.write(f"alpha={best_alpha_multi}\n")
        f.write(f"theta_norm={theta_norm.tolist()}\n")
        f.write(f"theta_raw={theta_raw.tolist()}\n")
        f.write("\nPredictions:\n")
        for pt in PRED_POINTS:
            f.write(f"{pt} -> {predict_multivariate_raw(pt):.6f}\n")

    if SAVE_PDFS:
        pdf_path = os.path.join(OUT_DIR, "gd_report.pdf")
        with PdfPages(pdf_path) as pdf:
            plt.figure(figsize=(8.5,11))
            plt.axis("off")
            lines = []
            lines.append("Gradient Descent experiments (summary)\n")
            lines.append(f"Data path: {DATA_PATH}")
            lines.append("\nUnivariate results:")
            for col in ['x1','x2','x3']:
                r = uni_results[col]
                lines.append(f" {col}: alpha={r['alpha']}, theta={r['theta'].tolist()}, final_cost={r['final_cost']:.6e}, iters={r['iters']}")
            lines.append("\nMultivariate (normalized) theta:")
            lines.append(f" alpha={best_alpha_multi}, theta_norm={theta_norm.tolist()}, theta_raw={theta_raw.tolist()}, final_cost={best_multi['final_cost']:.6e}")
            plt.text(0.01, 0.99, "\n".join(lines), va='top', fontsize=10)
            pdf.savefig()
            plt.close()

            for col in ['x1','x2','x3']:
                r = uni_results[col]
                x = df[col].values
                y = df['y'].values

                plt.figure(figsize=(8.5,6))
                plt.scatter(x, y, s=20)
                xs = np.linspace(np.min(x), np.max(x), 200)
                ys = r['theta'][0] + r['theta'][1] * xs
                plt.plot(xs, ys, linewidth=2)
                plt.title(f"{col} fit (alpha={r['alpha']})")
                pdf.savefig()
                plt.close()

                plt.figure(figsize=(8.5,6))
                plt.plot(np.arange(1,len(r['J_hist'])+1), r['J_hist'])
                plt.title(f"{col} loss (alpha={r['alpha']})")
                pdf.savefig()
                plt.close()

            plt.figure(figsize=(8.5,6))
            plt.plot(np.arange(1,len(best_multi['J_hist'])+1), best_multi['J_hist'])
            plt.title(f"Multivariate loss (best alpha={best_alpha_multi})")
            pdf.savefig()
            plt.close()
        print("Saved PDF:", pdf_path)


if __name__ == "__main__":
    main()