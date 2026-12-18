"""
sdufseval.algs: feature selection methods shipped with FSEVAL.

Every public function returns one score per feature, higher meaning more important, and
can be registered in FSEVAL directly. Functions with y use it only to set the number of
clusters to the number of classes; they are registered as "supervised" for that reason.

    Variance, Correlation, Laplacian, Random                  unsupervised
    VCSDFS                                                    unsupervised
    LIDFS      (Chelly et al.)                                unsupervised
    MCFS       (Cai, Zhang, He 2010)                          supervised (y -> n_clusters)
    SCFS       (Parsa, Zare, Ghatee 2020)                     supervised (y -> n_clusters)
    SOGFS, LLSRFS (llrfs repository, fast linear algebra)     supervised (y -> c)
    BLUFS      (Liu, Ju, Xiu, Liu, Pattern Recognit. 2027)    supervised (y -> c), stochastic

Supervised methods (SUPERVISED_METHODS), from well-known libraries:
    Fisher     Fisher score; scikit-learn f_classif scaled by (c - 1) / (n - c)
    MutualInfo scikit-learn mutual_info_classif (Kraskov / Ross estimator)
    RandomForest  impurity importance of scikit-learn's RandomForestClassifier
    ReliefF    skrebate (Urbanowicz et al. 2018)
    mRMR       mrmr_selection, FCQ scheme (F-statistic / mean |Pearson|, Ding and Peng 2005)
    STG        stochastic gates, stg package (Yamada et al., ICML 2020)
    LassoNet   lassonet package (Lemhadri et al., JMLR 2021)
    HSICLasso  block HSIC Lasso, pyHSICLasso (Yamada et al. 2014; Climente-Gonzalez et al. 2019)
    GiniDC     Gini distance correlation (Dang et al., Scand. J. Stat. 2021), the screening
               statistic of Sang and Dang (J. Multivariate Anal. 2024); fast filter, O(n log n) per feature
    KFilter    fused Kolmogorov filter (Mai and Zou, Ann. Stat. 2015) with the classes as slices;
               fast filter, O(K^2 n) per feature after sorting

UNSUPERVISED_METHODS, SUPERVISED_METHODS and ALL_METHODS are ready-made method lists for
FSEVAL.run(), configured as in the benchmark. RUNTIME_METHODS is ALL_METHODS for FSEVAL.timer(),
with the authors' original (slower) SOGFS and LLSRFS code in place of the fast versions. Packages needed by one method only (listed in
requirements-algs.txt) are imported when that method is called. The code is that of fsdep.py,
llrfs_fast.py, blufs.py and the LIDFS repository; changes: no printing (VCSDFS), errors are
raised instead of returning None, and the LIDFS default k is 5 (the value of the benchmark).
"""
import math

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from sklearn import linear_model
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

from .utils import (eps, set_solver, n_classes, as_frame_values, construct_W, mle,
                    optional_import, legacy_collections, legacy_linalg, quiet, torch_device, global_seed,
                   _cmeans_initialization, _eig_lastk, _eigh_sym_smallest, _estimateReg,
                   _local_structure_learning, _apply_inverse, _double_center,
                   normalize_rows, eu_dist2, construct_w_knn_heat, gaussian_kernel_rows,
                   pairwise_sq, laplacian, stop_pencf)


# =========================================================================================
# Algorithm internals
# =========================================================================================

def _scfs(X, **kwargs):
    # float64: with integer X, X.T @ X and X @ X.T overflow silently. XTX and XX are used if given in floating
    # point, otherwise computed here. seed (default 0): fuzzy c-means is initialized randomly.
    X = np.asarray(X, dtype=np.float64)
    alpha = kwargs['alpha']
    beta = kwargs['beta']
    gamma = 1e+6

    XX = kwargs.get('XX')
    XTX = kwargs.get('XTX')
    if XX is None or not np.issubdtype(np.asarray(XX).dtype, np.floating):
        XX = X @ X.T
    if XTX is None or not np.issubdtype(np.asarray(XTX).dtype, np.floating):
        XTX = X.T @ X
    c = kwargs['n_clusters']
    n, p = X.shape
    np.random.seed(kwargs.get('seed', 0))

    G = _cmeans_initialization(X, n, c)
    GG = np.dot(G, np.transpose(G))
    GTG = np.dot(np.transpose(G), G)

    D = np.identity(p)
    one = np.ones((n, n), dtype=np.float64)

    maxIter = 1000
    obj = np.zeros(maxIter)

    for iter_step in range(maxIter):
        T = np.linalg.inv(alpha * XTX + beta * D + 1e-6 * np.eye(p))
        W = np.dot(T, alpha * np.dot(np.transpose(X), G))
        temp = np.sqrt((W*W).sum(1))
        temp[temp < 1e-16] = 1e-16
        temp = 0.5 / temp
        D = np.diag(temp)

        M = np.dot(XX + n*gamma*one, G)

        num = 2 * M + alpha * np.dot(X, W)
        den = np.dot(M, GTG) + np.dot(GG, M) + alpha * G

        T0 = np.divide(num, den)
        G = G * np.array(T0)

        GG = np.dot(G, np.transpose(G))
        GTG = np.dot(np.transpose(G), G)
        GGone = np.dot(GG, one)

        obj[iter_step] = np.linalg.norm(X - np.dot(GG, X), 'fro')**2 + alpha * np.linalg.norm(np.dot(X, W) - G, 'fro')**2 + beta * (np.sqrt((W*W).sum(1))).sum() + gamma * np.linalg.norm(GGone-one, 'fro')**2
        if iter_step >= 1 and math.fabs(obj[iter_step] - obj[iter_step-1])/obj[iter_step] < 1e-5:
            break
    return (W * W).sum(1)


def _vcsdfs(X, rho, itermax):
    """
    Implements the VCSDFS function in Python, hardcoded for k=1.

    Args:
        X (np.ndarray): Input data matrix (n_samples, n_features).
        rho (float): Regularization parameter.
        itermax (int): Maximum number of iterations.

    Returns:
        np.ndarray: A vector (n_features,) of feature importance scores.
    """
    
    X = np.asarray(X, dtype=np.float64)  # with integer X, X.T @ X overflows silently

    # Get the number of features (d)
    if X.ndim != 2:
        raise ValueError(f"VCSDFS expects a 2-D array, got shape {X.shape}")
    _, d = X.shape

    # --- Hardcode k=1 ---
    k = 1
    
    # Initialize W with random values (shape will be d x 1)
    np.random.seed(0) # for reproducibility
    W = np.random.rand(d, k)
    
    # Pre-calculate X transpose * X
    XX = X.T @ X
    
    # Pre-calculate (X'X)^2
    XXX = XX @ XX 
    
    iter_count = 1
    
    # Create the matrix for the rho term
    rho_ones_matrix = rho * np.ones((d, d))

    while iter_count != itermax:
        # Calculate SW = (X'X)^2 * W + rho * W
        SW = (XXX @ W) + (rho * W)
        
        # Calculate A = X'X * W
        A = XX @ W
        
        # Calculate FW = A * (W') * A + rho * ones(d, d) * W
        term1 = A @ W.T @ A
        term2 = rho_ones_matrix @ W
        FW = term1 + term2

        # Add a small epsilon to prevent division by zero
        epsilon = 1e-9 
        
        # re1 = rdivide(SW, FW) -> element-wise division
        re1 = SW / (FW + epsilon) 
        
        # re1 = re1.^(1/4) -> element-wise power
        re1_positive = np.maximum(re1, 0)
        re1 = np.power(re1_positive, 0.25) 
        
        # W = W .* re1 -> element-wise multiplication
        W = W * re1
        
        iter_count += 1
        
        
    # tempVector = sum(W.^2, 2)
    FI = np.sum(np.square(W), axis=1)
    
    return FI


def _mcfs(X, n_selected_features, **kwargs):
    """
    This function implements unsupervised feature selection for multi-cluster data.

    Input
    -----
    X: {numpy array}, shape (n_samples, n_features)
        input data
    n_selected_features: {int}
        number of features to select
    kwargs: {dictionary}
        W: {sparse matrix}, shape (n_samples, n_samples)
            affinity matrix
        n_clusters: {int}
            number of clusters (default is 5)

    Output
    ------
    W: {numpy array}, shape(n_features, n_clusters)
        feature weight matrix

    Reference
    ---------
    Cai, Deng et al. "Unsupervised Feature Selection for Multi-Cluster Data." KDD 2010.
    """

    # float64 copy: construct_W normalizes the rows of X in place (cosine metric), which would modify the
    # caller's array and truncate integer data. The regression below uses the row-normalized copy, as in
    # scikit-feature.
    X = np.array(X, dtype=np.float64)

    # use the default affinity matrix
    if 'W' not in kwargs:
        W = construct_W(X)
    else:
        W = kwargs['W']
    # default number of clusters is 5
    if 'n_clusters' not in kwargs:
        n_clusters = 5
    else:
        n_clusters = kwargs['n_clusters']

    # solve the generalized eigen-decomposition problem and get the top K
    # eigen-vectors with respect to the smallest eigenvalues
    W = W.toarray()
    W = (W + W.T) / 2
    W_norm = np.diag(np.sqrt(1 / W.sum(1)))
    W = np.dot(W_norm, np.dot(W, W_norm))
    WT = W.T
    W[W < WT] = WT[W < WT]
    eigen_value, ul = scipy.linalg.eigh(a=W)
    Y = np.dot(W_norm, ul[:, -1*n_clusters-1:-1])

    # solve K L1-regularized regression problem using LARs algorithm with cardinality constraint being d
    n_sample, n_feature = X.shape
    W = np.zeros((n_feature, n_clusters))
    for i in range(n_clusters):
        clf = linear_model.Lars(n_nonzero_coefs=n_selected_features)
        clf.fit(X, Y[:, i])
        W[:, i] = clf.coef_
    return W.max(1)


def _laplacian_score(df, k=5):
    """
    Calculates feature importance using the Laplacian Score.
    Features that respect the data's manifold structure are more important.
    This function returns an importance score where high is good
    (inverted from the original paper's "score" where low is good).
    
    Parameters:
    - df: pandas DataFrame (n_samples, n_features)
    - k: number of nearest neighbors for the graph
    
    Returns:
    - importance_scores: numpy array (n_features,) of scores. High score = high importance.
    """
    x = df.values
    n_samples, n_features = x.shape
    
    if n_samples < k + 1:
        k = n_samples - 1 # Adjust k if n_samples is small
    
    if k <= 0:
        # Not enough samples to build a graph, fall back to variance
        return np.var(df.values, axis=0)

    # 1. Construct affinity matrix S (k-NN graph)
    # 'connectivity' mode gives a binary matrix
    try:
        S_sparse = kneighbors_graph(x, n_neighbors=k, mode='connectivity', include_self=False)
        S = S_sparse.toarray()
        S = np.maximum(S, S.T) # Symmetrize the graph
    except Exception:
        # Fallback in case kneighbors_graph fails (e.g., all points identical)
        return np.var(df.values, axis=0)

    # 2. Compute Laplacian L = D - S
    D = np.diag(S.sum(axis=1))
    L = D - S
    
    # 3. Compute scores for each feature
    ones_vec = np.ones(n_samples)
    D_sum = np.sum(S) # Total sum of D matrix diagonal (or S matrix)
    
    if D_sum < eps:
        # All points are isolated, no graph structure. Fall back to variance.
        return np.var(df.values, axis=0)

    scores = []
    for j in range(n_features):
        f_j = x[:, j]
        
        # Centered feature: f_j_tilde
        f_j_D_1 = f_j.T @ D @ ones_vec
        f_j_tilde = f_j - (f_j_D_1 / D_sum) * ones_vec
        
        # Numerator: f_j_tilde.T @ L @ f_j_tilde
        num = f_j_tilde.T @ L @ f_j_tilde
        
        # Denominator: f_j_tilde.T @ D @ f_j_tilde
        den = f_j_tilde.T @ D @ f_j_tilde
        
        if den < eps:
            # Feature is constant or has no variance on the graph
            # This is a bad feature. Original score is inf.
            lap_score = np.inf
        else:
            lap_score = num / den # Original score (low is good)
        
        scores.append(lap_score)
        
    scores = np.array(scores)
    
    # 4. Invert scores so high is good
    # Handle inf values correctly (they become 0 importance)
    importance_scores = 1.0 / (scores + eps)
    
    return importance_scores


def _correlation(df):
    """
    Calculates feature importance based on inverted average absolute correlation.
    Features that are less correlated with other features are considered more important.
    Score = 1.0 - (average absolute correlation with other features)
    
    Parameters:
    - df: pandas DataFrame (n_samples, n_features)
    
    Returns:
    - importance_scores: numpy array (n_features,) of scores. High score = high importance.
    """
    x = df.values
    
    if x.shape[1] == 1:
        # Only one feature, it's trivially important
        return np.array([1.0])
        
    # rowvar=False: columns are features
    corr_matrix = np.abs(np.corrcoef(x, rowvar=False))
    
    # Set diagonal to 0 to ignore self-correlation
    np.fill_diagonal(corr_matrix, 0)
    
    # Calculate mean correlation with others
    n_features = x.shape[1]
    redundancy_scores = np.sum(corr_matrix, axis=1) / (n_features - 1)
            
    importance_scores = 1.0 - redundancy_scores
    return importance_scores


def _SOGFS_internal(x, c, para, ls0, f0, local_reg, iter_max=30):
    gamma, p, m = para
    n_sample, n_feature = x.shape
    ls = ls0
    f = f0
    k = 15
    lambda_ = local_reg
    w = np.zeros((n_feature, m))
    for iter_ in range(iter_max):
        xlx = (x.T @ ls) @ x
        xlx = np.maximum(xlx, xlx.T)  # the symmetrisation of _eig_lastk, done once
        qd = np.ones(n_feature)       # q = I
        obj1 = []
        for iter_i in range(10):
            lsq = xlx.copy()
            lsq[np.diag_indices(n_feature)] += gamma * qd
            w = _eigh_sym_smallest(lsq, m)
            del lsq
            q_temp = (w * w).sum(1) + eps
            qd = np.power(q_temp, (p - 2) / 2) * p / 2
            # trace(w' (xlx + gamma diag(qd)) w)
            obj1_temp = np.sum(w * (xlx @ w)) + gamma * np.sum(qd * (w * w).sum(1))
            obj1.append(obj1_temp)
            if iter_i > 1 and abs(obj1[iter_i] - obj1[iter_i - 1]) < 1e-3:
                break
        x2 = x @ w
        dist_x = pairwise_distances(x2) ** 2
        f_old = f
        dist_f = lambda_ * pairwise_distances(f) ** 2
        s = _local_structure_learning(k, local_reg, dist_x, dist_f, 0)
        ls = np.diag(s.sum(0)) - s
        f, e_val = _eig_lastk(ls, c, n_values=c + 1)
        fn1 = np.sum(e_val[:c])
        fn2 = np.sum(e_val[:c + 1])
        if fn1 > 10e-10:
            lambda_ *= 2
        elif fn2 < 10e-10:
            lambda_ /= 2
            f = f_old
        else:
            break
    return w, s


def sogfs_feature_importance(x, c, k=15, m=None, gamma=1.0, p=0.1, iter_max=30):
    x = as_frame_values(x)
    if m is None:
        m = c
    para = (gamma, p, m)
    dist_x_init = pairwise_distances(x) ** 2
    local_reg, s_init = _estimateReg(dist_x_init, k)
    s_init = (s_init + s_init.T) / 2
    ls0 = np.diag(s_init.sum(0)) - s_init
    f0, _ = _eig_lastk(ls0, c)
    w, s = _SOGFS_internal(x, c, para, ls0, f0, local_reg, iter_max)
    return (w * w).sum(1)


def _LLSRFS_internal(x, c, para, s0, f0, local_reg, max_iter=100):
    para_b, lamb_p, lamb_w = para
    n_feature, n_sample = x.shape
    xh = x - x.mean(axis=1, keepdims=True)  # x H
    x_sq = x * x
    s = s0
    f = f0
    k = 5
    lamb_f = local_reg
    w_v = np.ones(n_feature) / n_feature
    wm_vec = w_v.copy()  # diagonal of w_m (w_v at the start, w_v ** para_b afterwards)
    for iter_ in range(max_iter):
        w_inv = 1.0 / wm_vec
        p_x = _apply_inverse(xh, lamb_w * (w_inv * w_inv), x)
        hf = f - f.mean(axis=0, keepdims=True)  # H f
        p = p_x @ hf
        w_u = np.power((p * p).sum(1) + eps, 1 / (2 * para_b + 1))
        # dl_k = sum_ij s_ij (x_ki - x_kj)^2  (s symmetric)
        dl = 2 * (x_sq @ s.sum(1)) - 2 * np.sum((x @ s) * x, axis=1)
        w_l = np.power(dl + eps, 1 / (2 * para_b + 1))
        w_v = w_u / w_l
        w_v /= np.sum(w_v)
        wm_vec = np.power(w_v, para_b)
        x2 = np.sqrt(w_v)[:, None] * x
        dist_x = pairwise_distances(x2.T) ** 2
        f_old = f
        dist_f = lamb_f * pairwise_distances(f) ** 2
        s = _local_structure_learning(k, local_reg, dist_x, dist_f, 0)
        ls = np.diag(s.sum(0)) - s
        M = np.eye(n_sample) - x.T @ p_x
        lm = lamb_p * _double_center(M) + lamb_f * ls
        f, _ = _eig_lastk(lm, c)
        _, e_val = _eig_lastk(ls, 0, n_values=c + 1, vectors=False)
        fn1 = np.sum(e_val[:c])
        fn2 = np.sum(e_val[:c + 1])
        if fn1 > 10e-10:
            lamb_f *= 2
        elif fn2 < 10e-10:
            lamb_f /= 2
            f = f_old
        else:
            break
    return w_v, s


def llsrfs_feature_importance(x_init, c, k=5, para_b=0.5, lamb_p=1.0, lamb_w=1.0, max_iter=100):
    x_init = as_frame_values(x_init)
    x = x_init.T
    para = (para_b, lamb_p, lamb_w)
    dist_x_init = pairwise_distances(x_init) ** 2
    local_reg, s0 = _estimateReg(dist_x_init, k)
    s0 = (s0 + s0.T) / 2
    ls_init = np.diag(s0.sum(0)) - s0
    f0, _ = _eig_lastk(ls_init, c)
    w_v, s = _LLSRFS_internal(x, c, para, s0, f0, local_reg, max_iter)
    return w_v


def optimize_w(X, Y, lam, beta, LP, W, tau2):
    """OptimizeW.m: W = ((tau2 + lam) I + beta X LP X' + X X') \\ (X Y + tau2 W).
    For d > n (and tau2 = 0) the same solution is obtained in n x n form,
    W = X (lam I + (I + beta LP) X'X)^-1 Y, since A W = X Y for that W."""
    d, n = X.shape
    if d > n and tau2 == 0:
        M = np.eye(n) + beta * LP
        B = np.linalg.solve(lam * np.eye(n) + M @ (X.T @ X), Y)
        return X @ B
    A = (tau2 + lam) * np.eye(d) + beta * X @ LP @ X.T + X @ X.T
    return np.linalg.solve(A, X @ Y + tau2 * W)


def optimize_p(W, X, P_prev, k, mu, tau):
    """OptimizeP.m (function OPTIMIZEP), column by column. rho is computed as in the code,
    rho = (1/k) sum_j (eta_j / (2 mu) - tau / (mu + tau) P_prev_j)."""
    n = X.shape[1]
    eta = pairwise_sq(W.T @ X)
    c1, c2 = 1 / (2 * mu), tau / (mu + tau)
    if k >= n:  # all neighbours (BLUFS.m): same formula without sorting
        rho = np.mean(c1 * eta - c2 * P_prev, axis=0)
        return np.maximum(-c1 * eta + c2 * P_prev + rho[None, :], 0)
    P = np.zeros((n, n))
    for i in range(n):
        idx = np.argsort(eta[:, i], kind="stable")[:k]
        e = eta[idx, i]
        rho = np.sum((1 / k) * (c1 * e - c2 * P_prev[idx, i]))
        P[idx, i] = np.maximum(-e * c1 + c2 * P_prev[idx, i] + rho, 0)
    return P


def optimize_y(NS, W, Y, tau3, alpha, X, maxit=100):
    """OptimizeY.m: Y on the Stiefel manifold, h(Y) = -alpha tr(Y'SY) + ||X'W - Y||^2."""
    XW = X.T @ W

    def fun(Z):
        R = XW - Z
        SZ = NS @ Z
        loss = -alpha * np.trace(Z.T @ SZ) + np.linalg.norm(R) ** 2 + tau3 * np.linalg.norm(Z - Y) ** 2
        grad = -2 * R - 2 * alpha * SZ + 2 * tau3 * (Z - Y)
        return loss, grad

    return stop_pencf(fun, Y.copy(), maxit)


def init_y(n, c, rng):
    """Random one-hot F, Y = F (F'F)^-1/2 as in BLUFS.m (redrawn if a column is empty)."""
    while True:
        labels = rng.integers(0, c, n)
        if np.bincount(labels, minlength=c).min() > 0:
            break
    F = np.zeros((n, c))
    F[np.arange(n), labels] = 1
    return F / np.sqrt(F.sum(axis=0))


def _blufs(X, c, beta=1.0, lam=1.0, alpha=1.0, mu=1.0, k=None, tau1=0.8,
          maxiter=50, tol=1e-3, p_init="closed_form", rng=None, Y0=None, return_all=False):
    """X: samples x features. Returns the feature scores (row norms of W)."""
    rng = np.random.default_rng(rng)
    X = normalize_rows(np.asarray(X, dtype=float).T)  # d x n, features to unit norm
    d, n = X.shape
    k = n if k is None else k
    tau2 = tau3 = 0.0

    optt = eu_dist2(X.T).mean()
    S = construct_w_knn_heat(X.T, 10, optt)
    dd = np.sqrt(1 / np.maximum(S.sum(axis=1), 1e-7))
    NS = sp.csr_matrix(dd[:, None] * S * dd[None, :])

    W = np.zeros((d, c))  # only enters through tau2 * W, and tau2 = 0
    if p_init == "gaussian":
        P = gaussian_kernel_rows(X.T, 3)
    else:
        P = optimize_p(np.eye(d), X, np.zeros((n, n)), k, mu, 0.0)
    LP = laplacian(P)
    Y = init_y(n, c, rng) if Y0 is None else np.asarray(Y0, dtype=float)

    obj = []
    for it in range(maxiter):
        W = optimize_w(X, Y, lam, beta, LP, W, tau2)
        P = optimize_p(W, X, P, k, mu, tau1)
        LP = laplacian(P)
        Y = optimize_y(NS, W, Y, tau3, alpha, X)
        term1 = beta * pairwise_sq(W.T @ X) * P
        f = (np.linalg.norm(term1) ** 2 + mu * np.linalg.norm(P) ** 2
             + np.linalg.norm(X.T @ W - Y) ** 2 + lam * np.linalg.norm(W) ** 2
             - alpha * np.trace(Y.T @ (NS @ Y)))
        obj.append(f)
        if it > 0:
            if abs(obj[-1] - obj[-2]) / (1 + abs(obj[-2])) < tol or obj[-1] == 0:
                break
    scores = np.linalg.norm(W, axis=1)
    if return_all:
        return scores, W, P, Y, obj
    return scores


def _lidfs(X, k: int = 5):
    """
    LIDFS feature importance scores.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input data matrix (samples × features).  May also be a pandas
        DataFrame; it will be converted to a numpy array.
    k : int, default=5
        Number of nearest neighbors used for the LID estimate.
        Must satisfy 1 ≤ k < n_features.

    Returns
    -------
    FI : ndarray of shape (n_features,)
        Feature importance scores (higher = more important).
        Features that are neighbors of already selected high-LID
        features receive a negative adjustment to promote diversity.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"Expected 2-D array, got shape {X.shape}")

    n_samples, n_features = X.shape
    if n_features < 2:
        return np.ones(n_features)

    # Treat each *feature* as a point in R^{n_samples}
    X_feat = X.T  # shape (d, n)

    k = min(k, n_features - 1)
    if k < 1:
        return np.ones(n_features)

    # Nearest-neighbor graph among features
    nbrs = NearestNeighbors(
        n_neighbors=k + 1,
        algorithm="kd_tree",
        metric="euclidean",
    ).fit(X_feat)
    distances, indices = nbrs.kneighbors(X_feat)

    # LID of every feature (exclude the zero self-distance)
    FI = mle(distances[:, 1 : k + 1])

    # Guard against zero / negative (very rare numerical issues)
    FI = np.maximum(FI, 1e-6)

    # Invert: lower intrinsic dimension → higher importance
    FI = 1.0 / FI

    # Rank features by importance (descending)
    sorted_idx = np.argsort(FI)[::-1]

    # Greedy selection that prefers non-neighbors of already chosen features
    selected = []
    reserved = []

    for i in sorted_idx:
        is_neighbor = False
        for j in selected:
            if i in indices[j, 1 : k + 1]:
                is_neighbor = True
                break
        if is_neighbor:
            reserved.append(i)
        else:
            selected.append(i)

    # Softly penalise the reserved (redundant) features
    if reserved:
        max_fi = FI[sorted_idx[0]]
        for r in reserved:
            FI[r] = -(1.0 - FI[r] / max_fi)

    return FI


# =========================================================================================
# Public API (FSEVAL-ready)
# =========================================================================================

def variance(X):
    """Variance of each feature."""
    return np.var(as_frame_values(X), axis=0)


def correlation(X):
    """One minus the mean absolute correlation with the other features."""
    return _correlation(pd.DataFrame(np.asarray(X, dtype=float)))


def laplacian_score(X, k=5):
    """Laplacian Score (He, Cai, Niyogi 2005) on a symmetric binary kNN graph, as 1/score."""
    return _laplacian_score(pd.DataFrame(np.asarray(X, dtype=float)), k=k)


def random_scores(X):
    """Uniform random scores from numpy's global RNG (seeded by FSEVAL per repetition)."""
    return np.random.rand(np.asarray(X).shape[1])


def vcsdfs(X, rho=0.1, itermax=30):
    """VCSDFS (Karami et al. 2023), k = 1; defaults as in the benchmark."""
    return _vcsdfs(X, rho, itermax)


def lidfs(X, k=5):
    """LIDFS: inverse MLE of the LID of each feature, with neighbour de-redundancy."""
    return _lidfs(X, k=k)


def mcfs(X, y, n_selected_features=None):
    """MCFS with as many clusters as classes; affinity graph of construct_W defaults.
    n_selected_features (the LARS cardinality) defaults to all features, as in the benchmark."""
    if n_selected_features is None:
        n_selected_features = np.shape(X)[1]
    return _mcfs(X, n_selected_features, n_clusters=n_classes(y))


def scfs(X, y, alpha=1, beta=1, seed=0):
    """SCFS with as many clusters as classes; defaults as in the benchmark."""
    return _scfs(X, alpha=alpha, beta=beta, n_clusters=n_classes(y), seed=seed)


def sogfs(X, y, k=15, m=None, gamma=1.0, p=0.1, solver="eigh"):
    """SOGFS with c = number of classes."""
    set_solver(solver)
    return sogfs_feature_importance(X, n_classes(y), k=k, m=m, gamma=gamma, p=p)


def llsrfs(X, y, k=5, para_b=0.5, lamb_p=1.0, lamb_w=1.0, solver="eigh"):
    """LLSRFS with c = number of classes."""
    set_solver(solver)
    return llsrfs_feature_importance(X, n_classes(y), k=k, para_b=para_b, lamb_p=lamb_p,
                                     lamb_w=lamb_w)


def blufs(X, y, beta=1.0, lam=1.0, alpha=1.0, mu=1.0, random_state=None):
    """BLUFS with c = number of classes. Without random_state the seed is drawn from numpy's
    global RNG, which FSEVAL seeds per repetition."""
    if random_state is None:
        random_state = np.random.randint(0, 2 ** 31 - 1)
    return _blufs(X, n_classes(y), beta=beta, lam=lam, alpha=alpha, mu=mu, rng=random_state)


# =========================================================================================
# Benchmark configuration
# =========================================================================================

# Values used in the benchmark (also the functions' defaults; MCFS uses all features as the
# LARS cardinality). The method lists use these dicts, so values changed here take effect.
PARAMS = {
    "VCSDFS": {"rho": 0.1, "itermax": 30},
    "SCFS": {"alpha": 1, "beta": 1},
    "SOGFS": {"solver": "eigh"},
    "LLSRFS": {"solver": "eigh"},
}


UNSUPERVISED_METHODS = [
    {"name": "Variance", "type": "unsupervised", "func": variance},
    {"name": "Correlation", "type": "unsupervised", "func": correlation},
    {"name": "Laplacian", "type": "unsupervised", "func": laplacian_score, "params": {"k": 5}},
    {"name": "Random", "type": "unsupervised", "stochastic": True, "func": random_scores},
    {"name": "VCSDFS", "type": "unsupervised", "func": vcsdfs,
     "params": PARAMS["VCSDFS"]},
    {"name": "LIDFS", "type": "unsupervised", "func": lidfs, "params": {"k": 5}},
    {"name": "MCFS", "type": "supervised", "func": mcfs},
    {"name": "SCFS", "type": "supervised", "func": scfs,
     "params": PARAMS["SCFS"]},
    {"name": "SOGFS", "type": "supervised", "func": sogfs,
     "params": PARAMS["SOGFS"]},
    {"name": "LLSRFS", "type": "supervised", "func": llsrfs,
     "params": PARAMS["LLSRFS"]},
    {"name": "BLUFS", "type": "supervised", "stochastic": True, "func": blufs},
]


# =========================================================================================
# Supervised methods (library implementations)
# =========================================================================================

def fisher_score(X, y):
    """Fisher score sum_k n_k (mu_kj - mu_j)^2 / sum_k n_k sigma_kj^2. It equals the ANOVA F
    statistic times (c - 1) / (n - c); constant features give NaN (ranked last by FSEVAL)."""
    from sklearn.feature_selection import f_classif
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    c, n = n_classes(y), X.shape[0]
    F, _ = f_classif(X, y)
    return F * (c - 1) / (n - c)


def mutual_info(X, y, n_neighbors=3):
    """Mutual information between each feature and the class (scikit-learn defaults)."""
    from sklearn.feature_selection import mutual_info_classif
    return mutual_info_classif(np.asarray(X, dtype=float), np.asarray(y).ravel(),
                               n_neighbors=n_neighbors, random_state=global_seed())


def random_forest(X, y, n_estimators=100):
    """Impurity-based importance of a random forest (scikit-learn defaults)."""
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=global_seed())
    return rf.fit(np.asarray(X, dtype=float), np.asarray(y).ravel()).feature_importances_


def relieff(X, y, n_neighbors=10):
    """ReliefF (skrebate). k = min(n_neighbors, smallest class size - 1): skrebate counts an
    instance as its own nearest hit when its class has no more than k other members.
    multiclass_threshold > number of classes keeps skrebate from treating data sets with
    more than 10 classes as regression. Miss classes are weighted equally (skrebate), not by
    their prior as in Robnik-Sikonja and Kononenko (2003); the two agree for balanced classes."""
    ReliefF = optional_import("skrebate", "skrebate", "ReliefF").ReliefF
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    _, counts = np.unique(y, return_counts=True)
    k = int(max(1, min(n_neighbors, counts.min() - 1)))
    model = ReliefF(n_neighbors=k, multiclass_threshold=len(counts) + 1, n_jobs=1)
    return model.fit(X, y).feature_importances_


def mrmr(X, y):
    """mRMR (mrmr_selection defaults: F-statistic relevance, mean absolute Pearson redundancy).
    Score = d - position in the selection order; features with zero relevance are not
    selected by the library and get NaN (ranked last by FSEVAL)."""
    mrmr_classif = optional_import("mrmr", "mrmr_selection", "mRMR").mrmr_classif
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    order = mrmr_classif(pd.DataFrame(X), pd.Series(np.asarray(y).ravel()), K=d, show_progress=False)
    scores = np.full(d, np.nan)
    scores[np.asarray(order, dtype=int)] = np.arange(d, d - len(order), -1)
    return scores


def stg(X, y, hidden_dims=(60, 20), activation="tanh", optimizer="SGD", learning_rate=0.1,
        sigma=0.5, lam=0.5, epochs=5000):
    """Stochastic gates (stg package) with the settings of the package's example; full batch,
    standardized features. Score = gate parameter mu (mode "raw"; the gate probability is
    clip(mu + 0.5, 0, 1), which would tie many features at 0 or 1)."""
    legacy_collections()
    torch = optional_import("torch", "torch", "STG")
    from sklearn.preprocessing import StandardScaler
    STG = optional_import("stg", "stg", "STG").STG
    seed = global_seed()
    torch.manual_seed(seed)
    Xs = StandardScaler().fit_transform(np.asarray(X, dtype=float))
    y = np.unique(np.asarray(y).ravel(), return_inverse=True)[1]  # class codes 0..K-1, as the loss requires
    model = STG(task_type="classification", input_dim=Xs.shape[1], output_dim=n_classes(y),
                hidden_dims=list(hidden_dims), activation=activation, optimizer=optimizer,
                learning_rate=learning_rate, batch_size=Xs.shape[0], feature_selection=True,
                sigma=sigma, lam=lam, random_state=seed, device=torch_device())
    with quiet():
        model.fit(Xs, y, nr_epochs=epochs, verbose=False, shuffle=True)
    return np.asarray(model.get_gates(mode="raw"), dtype=float)


def lassonet(X, y):
    """LassoNet (lassonet package defaults) on standardized features. Score = the penalty at
    which the feature leaves the model on the regularization path (feature_importances_)."""
    from sklearn.preprocessing import StandardScaler
    optional_import("torch", "torch", "LassoNet")
    LassoNetClassifier = optional_import("lassonet", "lassonet", "LassoNet").LassoNetClassifier
    seed = global_seed()
    Xs = StandardScaler().fit_transform(np.asarray(X, dtype=float))
    # class codes 0..K-1: LassoNet sizes its output layer as max(y) + 1 and fails on negative labels
    y = np.unique(np.asarray(y).ravel(), return_inverse=True)[1]
    model = LassoNetClassifier(random_state=seed, torch_seed=seed, verbose=0, device=torch_device())
    with quiet():
        model.path(Xs, y, return_state_dicts=False)
    fi = model.feature_importances_
    return np.asarray(fi.cpu() if hasattr(fi, "cpu") else fi, dtype=float)


def hsic_lasso(X, y, B=20, M=3):
    """Block HSIC Lasso (pyHSICLasso, default B = 20, M = 3). The Lasso path selects a subset;
    selected features are scored by their coefficient, all others get 0. At most d - 1 features
    are requested: pyHSICLasso's path runs one step past the requested number and fails with an
    empty argmax when that step has no feature left, i.e. whenever all d features enter."""
    HSICLasso = optional_import("pyHSICLasso", "pyHSICLasso", "HSIC Lasso").HSICLasso
    legacy_linalg()
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    h = HSICLasso()
    with quiet():
        h.input(X, np.asarray(y).ravel())
        h.classification(max(d - 1, 1), B=B, M=M, n_jobs=1)
    scores = np.zeros(d)
    scores[np.asarray(h.get_index(), dtype=int)] = np.asarray(h.get_index_score(), dtype=float)
    return scores


def _gini_mean_difference(Z):
    """Per column U-statistic C(m, 2)^-1 sum_{i<j} |z_i - z_j| = 2 sum_i (2i - m - 1) z_(i) / (m (m - 1))."""
    m = Z.shape[0]
    w = 2.0 * np.arange(1, m + 1) - m - 1
    return 2.0 * (w @ np.sort(Z, axis=0)) / (m * (m - 1))


def gini_distance_correlation(X, y):
    """Gini distance correlation between each feature and the class (Dang, Nguyen, Chen, Zhang,
    Scand. J. Stat. 2021), rho_j = (Delta_j - sum_k p_k Delta_jk) / Delta_j, with Delta_j the Gini
    mean difference E|X_j - X_j'| and Delta_jk the same within class k; estimated by U-statistics
    as in the screening procedure of Sang and Dang (J. Multivariate Anal. 2024; eq. 4 of arXiv:2304.08605). rho_j is 0 if and only if X_j and
    Y are independent, and does not depend on how classes are coded. Classes with a single sample
    contribute no pairs; constant features give NaN (ranked last by FSEVAL)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    total = _gini_mean_difference(X)
    within = np.zeros(X.shape[1])
    for c in np.unique(y):
        mask = y == c
        if mask.sum() > 1:
            within += mask.mean() * _gini_mean_difference(X[mask])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (total - within) / total, np.nan)


def kolmogorov_filter(X, y, max_block_mb=256):
    """Fused Kolmogorov filter (Mai and Zou, Ann. Stat. 2015) for a categorical response, whose
    slices are the classes: K_j = max over class pairs (l, m) of sup_x |F_j(x | l) - F_j(x | m)|,
    the largest two-sample Kolmogorov-Smirnov statistic. For two classes it is the Kolmogorov filter
    of Mai and Zou (Biometrika 2013). Invariant to monotone transformations of the features and to
    class coding. The class ECDFs are evaluated at every distinct value of a sorted column (equal to
    scipy.stats.ks_2samp's statistic, which also computes a p-value per feature and is ~100x slower);
    columns are processed in blocks of about max_block_mb."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    n, d = X.shape
    classes, codes = np.unique(y, return_inverse=True)
    K = classes.size
    sizes = np.bincount(codes, minlength=K)
    scores = np.zeros(d)
    if K < 2:
        return scores
    block = max(1, int(max_block_mb * 2 ** 20 // (8 * n * (K + 2))))
    for start in range(0, d, block):
        Xb = X[:, start:start + block]
        order = np.argsort(Xb, axis=0, kind="stable")
        xs = np.take_along_axis(Xb, order, axis=0)
        # ECDFs are compared after the last of tied values only.
        last = np.ones_like(xs, dtype=bool)
        last[:-1] = xs[1:] != xs[:-1]
        cdf = [np.cumsum(codes[order] == k, axis=0) / sizes[k] for k in range(K)]
        best = np.zeros(xs.shape[1])
        for a in range(K):
            for b in range(a + 1, K):
                best = np.maximum(best, np.max(np.abs(cdf[a] - cdf[b]) * last, axis=0))
        scores[start:start + block] = best
    return scores


SUPERVISED_METHODS = [
    {"name": "Fisher", "type": "supervised", "func": fisher_score},
    {"name": "MutualInfo", "type": "supervised", "func": mutual_info},
    {"name": "RandomForest", "type": "supervised", "stochastic": True, "func": random_forest},
    {"name": "ReliefF", "type": "supervised", "func": relieff, "params": {"n_neighbors": 10}},
    {"name": "mRMR", "type": "supervised", "func": mrmr},
    {"name": "STG", "type": "supervised", "stochastic": True, "func": stg},
    {"name": "LassoNet", "type": "supervised", "stochastic": True, "func": lassonet},
    {"name": "HSICLasso", "type": "supervised", "stochastic": True, "func": hsic_lasso},
    {"name": "GiniDC", "type": "supervised", "func": gini_distance_correlation},
    {"name": "KFilter", "type": "supervised", "func": kolmogorov_filter},
]

ALL_METHODS = UNSUPERVISED_METHODS + SUPERVISED_METHODS


# =========================================================================================
# Original SOGFS and LLSRFS (for runtime analyses)
# =========================================================================================
# The code of fsdep.py, from the authors' llrfs repository: general eigensolver
# (np.linalg.eig), dense matrices, Python loops. sogfs() and llsrfs() above run the same
# algorithms with faster linear algebra (with solver="eig" they reproduce these results:
# SOGFS bit for bit, LLSRFS to ~1e-15). The originals are kept so that runtime analyses
# measure the implementations the authors published.

def _orig_eig_lastk(a, k):
    a = np.maximum(a, a.T)
    e_vals, e_vecs = np.linalg.eig(a)
    e_vals = np.real(e_vals)
    e_vecs = np.real(e_vecs)
    sorted_indices = np.argsort(e_vals)
    return e_vecs[:, sorted_indices[:k]], e_vals[sorted_indices]


def _orig_estimateReg(distx, k):
    n_sample = distx.shape[0]
    idx = np.argsort(distx)
    distx1 = np.sort(distx)
    a = np.zeros((n_sample, n_sample))
    rr = np.zeros((n_sample, 1))
    for i in range(n_sample):
        di = distx1[i, 1:k + 2]
        rr[i] = 0.5 * (k * di[k] - sum(di[:k]))
        id_ = idx[i, 1:k + 2]
        a[i, id_] = (di[k] - di) / (k * di[k] - sum(di[:k]) + eps)
    r = np.mean(rr)
    return r, a


def _orig_EProjSimplex_new(v, k=1):
    ft = 1
    n = v.shape[0]
    v1 = np.zeros(n)
    v0 = v - np.mean(v) + k / n
    vmin = min(v0)
    if vmin < 0:
        f = 1
        lambda_m = 0
        while abs(f) > 10e-10:
            v1 = v0 - lambda_m
            posidx = v1 > 0
            npos = sum(posidx)
            g = -npos
            f = np.sum(v1[posidx]) - k
            lambda_m = lambda_m - f / g
            ft += 1
            if ft > 100:
                x = np.maximum(v1, 0)
                return x
        x = np.maximum(v1, 0)
    else:
        x = v0
    return x


def _orig_local_structure_learning(k, alpha, dist_x, dist_f, islocal):
    n_sample = dist_x.shape[0]
    s = np.zeros((n_sample, n_sample))
    idx = np.argsort(dist_x)
    for i_smp in range(n_sample):
        if islocal:
            idx_a0 = idx[i_smp, 1:k + 1]
        else:
            idx_a0 = np.arange(n_sample)
        dxi = dist_x[i_smp, idx_a0]
        dfi = dist_f[i_smp, idx_a0]
        ad = - (dxi + dfi) / (2 * alpha)
        s[i_smp, idx_a0] = _orig_EProjSimplex_new(ad)
    s = (s + s.T) / 2
    return s


def _orig_SOGFS_internal(x, c, para, ls0, f0, local_reg):
    gamma, p, m = para
    n_sample, n_feature = x.shape
    ls = ls0
    f = f0
    k = 15
    lambda_ = local_reg
    w = np.zeros((n_feature, m))
    iter_max = 30
    for iter_ in range(iter_max):
        q = np.eye(n_feature)
        xlx = np.dot(np.dot(x.T, ls), x)
        lsq = xlx + gamma * q
        obj1 = []
        for iter_i in range(10):
            w, _ = _orig_eig_lastk(lsq, m)
            q_temp = (w * w).sum(1) + eps
            q = np.diag(np.power(q_temp, (p - 2) / 2) * p / 2)
            lsq = xlx + gamma * q
            obj1_temp = np.trace(np.dot(np.dot(w.T, lsq), w))
            obj1.append(obj1_temp)
            if iter_i > 1 and abs(obj1[iter_i] - obj1[iter_i - 1]) < 1e-3:
                break
        x2 = np.dot(x, w)
        dist_x = pairwise_distances(x2) ** 2
        f_old = f
        dist_f = lambda_ * pairwise_distances(f) ** 2
        s = _orig_local_structure_learning(k, local_reg, dist_x, dist_f, 0)
        ls = np.diag(s.sum(0)) - s
        f, e_val = _orig_eig_lastk(ls, c)
        fn1 = np.sum(e_val[:c])
        fn2 = np.sum(e_val[:c + 1])
        if fn1 > 10e-10:
            lambda_ *= 2
        elif fn2 < 10e-10:
            lambda_ /= 2
            f = f_old
        else:
            break
    return w, s


def _orig_LLSRFS_internal(x, c, para, s0, f0, local_reg, sl_all):
    para_b, lamb_p, lamb_w = para
    n_feature, n_sample = x.shape
    h = np.eye(n_sample) - np.ones((n_sample, n_sample)) / n_sample
    xxt = np.dot(np.dot(x, h), x.T)
    s = s0
    f = f0
    k = 5
    lamb_f = local_reg
    w_v = np.ones(n_feature) / n_feature
    w_m = np.diag(w_v)
    max_iter = 100
    for iter_ in range(max_iter):
        w_ = np.linalg.inv(w_m)
        p_inv = np.linalg.inv(xxt + lamb_w * w_ * w_)
        p_x = np.dot(p_inv, x)
        p = np.dot(np.dot(p_x, h), f)
        w_u = np.power((p * p).sum(1) + eps, 1 / (2 * para_b + 1))
        dl = np.zeros(n_feature)
        for k_idx in range(n_feature):
            dl[k_idx] = np.sum(sl_all[k_idx] * s)
            w_l = np.power((dl[k_idx] + eps), 1 / (2 * para_b + 1))
            w_v[k_idx] = w_u[k_idx] / w_l
        w_v /= np.sum(w_v)
        w_m = np.diag(np.power(w_v, para_b))
        x2 = np.dot(np.diag(np.sqrt(w_v)), x)
        dist_x = pairwise_distances(x2.T) ** 2
        f_old = f
        dist_f = lamb_f * pairwise_distances(f) ** 2
        s = _orig_local_structure_learning(k, local_reg, dist_x, dist_f, 0)
        ls = np.diag(s.sum(0)) - s
        lm = lamb_p * np.dot(np.dot(h, (np.eye(n_sample) - np.dot(x.T, p_x))), h) + lamb_f * ls
        f, _ = _orig_eig_lastk(lm, c)
        _, e_val = _orig_eig_lastk(ls, c)
        fn1 = np.sum(e_val[:c])
        fn2 = np.sum(e_val[:c + 1])
        if fn1 > 10e-10:
            lamb_f *= 2
        elif fn2 < 10e-10:
            lamb_f /= 2
            f = f_old
        else:
            break
    return w_v, s


def sogfs_original(X, y, k=15, m=None, gamma=1.0, p=0.1):
    """SOGFS as published by the authors (slow); c = number of classes."""
    x = np.asarray(X, dtype=float)
    c = n_classes(y)
    if m is None:
        m = c
    para = (gamma, p, m)
    dist_x_init = pairwise_distances(x) ** 2
    local_reg, s_init = _orig_estimateReg(dist_x_init, k)
    s_init = (s_init + s_init.T) / 2
    ls0 = np.diag(s_init.sum(0)) - s_init
    f0, _ = _orig_eig_lastk(ls0, c)
    w, s = _orig_SOGFS_internal(x, c, para, ls0, f0, local_reg)
    return (w * w).sum(1)


def llsrfs_original(X, y, k=5, para_b=0.5, lamb_p=1.0, lamb_w=1.0):
    """LLSRFS as published by the authors (slow, p dense n x n matrices); c = number of classes."""
    x_init = np.asarray(X, dtype=float)
    c = n_classes(y)
    n_sample, n_feature = x_init.shape
    x = x_init.T
    para = (para_b, lamb_p, lamb_w)
    dist_x_init = pairwise_distances(x_init) ** 2
    local_reg, s0 = _orig_estimateReg(dist_x_init, k)
    s0 = (s0 + s0.T) / 2
    ls_init = np.diag(s0.sum(0)) - s0
    f0, _ = _orig_eig_lastk(ls_init, c)
    sl_all = []
    for i in range(n_feature):
        sl_all.append(pairwise_distances(x_init[:, i].reshape(n_sample, 1)) ** 2)
    sl_all = np.array(sl_all)
    w_v, s = _orig_LLSRFS_internal(x, c, para, s0, f0, local_reg, sl_all)
    return w_v


def _with_original(m):
    originals = {"SOGFS": sogfs_original, "LLSRFS": llsrfs_original}
    return {**m, "func": originals[m["name"]], "params": {}} if m["name"] in originals else m


# All methods for runtime analyses: as ALL_METHODS, with the authors' SOGFS and LLSRFS.
RUNTIME_METHODS = [_with_original(m) for m in ALL_METHODS]
