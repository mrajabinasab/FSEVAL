"""
utils.py: building blocks shared by the feature selection algorithms in algs.py.

Sources: construct_W (scikit-feature), mle (LIDFS repository, Levina and Bickel),
fuzzy c-means initialization (SCFS), graph and eigen helpers (SOGFS/LLSRFS, llrfs_fast.py),
and the MATLAB-toolbox helpers and Stiefel solver used by BLUFS (blufs.py).
The code is unchanged except for the imports and the error handling in construct_W.
"""
import collections
import collections.abc
import contextlib
import io
import types

import numpy as np
import pandas as pd
import importlib

import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse import csc_matrix, lil_matrix
from sklearn.metrics.pairwise import pairwise_distances

eps = np.spacing(1)

# Eigensolver of the SOGFS/LLSRFS helpers: "eigh" (symmetric, default) or "eig"
# (np.linalg.eig as in the original code, exact reproduction, slow).
SOLVER = "eigh"


def set_solver(solver):
    global SOLVER
    if solver not in ("eigh", "eig"):
        raise ValueError("solver must be 'eigh' or 'eig'")
    SOLVER = solver


def optional_import(module, package, method):
    """Import a package needed by one method only; fail with an install hint if missing."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"{method} needs the '{package}' package: pip install {package}") from e


def legacy_collections():
    """The stg package uses collections.Sequence, Set, ... which were moved to
    collections.abc in Python 3.10; restore the aliases before importing it."""
    for name in collections.abc.__all__:
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))


def legacy_linalg():
    """pyHSICLasso catches np.linalg.linalg.LinAlgError when a Lasso step meets a singular
    matrix; NumPy 2 removed np.linalg.linalg, so restore it as an alias before calling it."""
    if not hasattr(np.linalg, "linalg"):
        np.linalg.linalg = types.SimpleNamespace(LinAlgError=np.linalg.LinAlgError)


@contextlib.contextmanager
def quiet():
    """Silence a library that prints to stdout (it would break FSEVAL's progress bar)."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def torch_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def global_seed():
    """A seed drawn from numpy's global RNG, which FSEVAL seeds per repetition."""
    return int(np.random.randint(0, 2 ** 31 - 1))


def n_classes(y):
    """Number of classes; methods registered as supervised use y only for this."""
    return len(np.unique(np.asarray(y).ravel()))


def as_frame_values(X):
    """The array the original functions work on (df.values: same memory layout, hence the
    same rounding in the BLAS calls)."""
    return pd.DataFrame(np.asarray(X, dtype=np.float64)).values


# ----------------------------------- affinity graphs -----------------------------------

def construct_W(X, **kwargs):
    r"""
    Construct the affinity matrix W through different ways

    Notes
    -----
    if kwargs is null, use the default parameter settings;
    if kwargs is not null, construct the affinity matrix according to parameters in kwargs

    Input
    -----
    X: {numpy array}, shape (n_samples, n_features)
        input data
    kwargs: {dictionary}
        parameters to construct different affinity matrix W:
        y: {numpy array}, shape (n_samples, 1)
            the true label information needed under the 'supervised' neighbor mode
        metric: {string}
            choices for different distance measures
            'euclidean' - use euclidean distance
            'cosine' - use cosine distance (default)
        neighbor_mode: {string}
            indicates how to construct the graph
            'knn' - put an edge between two nodes if and only if they are among the
                    k nearest neighbors of each other (default)
            'supervised' - put an edge between two nodes if they belong to same class
                    and they are among the k nearest neighbors of each other
        weight_mode: {string}
            indicates how to assign weights for each edge in the graph
            'binary' - 0-1 weighting, every edge receives weight of 1 (default)
            'heat_kernel' - if nodes i and j are connected, put weight W_ij = exp(-norm(x_i - x_j)/2t^2)
                            this weight mode can only be used under 'euclidean' metric and you are required
                            to provide the parameter t
            'cosine' - if nodes i and j are connected, put weight cosine(x_i,x_j).
                        this weight mode can only be used under 'cosine' metric
        k: {int}
            choices for the number of neighbors (default k = 5)
        t: {float}
            parameter for the 'heat_kernel' weight_mode
        fisher_score: {boolean}
            indicates whether to build the affinity matrix in a fisher score way, in which W_ij = 1/n_l if yi = yj = l;
            otherwise W_ij = 0 (default fisher_score = false)
        reliefF: {boolean}
            indicates whether to build the affinity matrix in a reliefF way, NH(x) and NM(x,y) denotes a set of
            k nearest points to x with the same class as x, and a different class (the class y), respectively.
            W_ij = 1 if i = j; W_ij = 1/k if x_j \in NH(x_i); W_ij = -1/(c-1)k if x_j \in NM(x_i, y) (default reliefF = false)

    Output
    ------
    W: {sparse matrix}, shape (n_samples, n_samples)
        output affinity matrix W
    """

    # default metric is 'cosine'
    if 'metric' not in kwargs.keys():
        kwargs['metric'] = 'cosine'

    # default neighbor mode is 'knn' and default neighbor size is 5
    if 'neighbor_mode' not in kwargs.keys():
        kwargs['neighbor_mode'] = 'knn'
    if kwargs['neighbor_mode'] == 'knn' and 'k' not in kwargs.keys():
        kwargs['k'] = 5
    if kwargs['neighbor_mode'] == 'supervised' and 'k' not in kwargs.keys():
        kwargs['k'] = 5
    if kwargs['neighbor_mode'] == 'supervised' and 'y' not in kwargs.keys():
        raise ValueError("construct_W: labels 'y' are required in the supervised neighbor mode")

    # default weight mode is 'binary', default t in heat kernel mode is 1
    if 'weight_mode' not in kwargs.keys():
        kwargs['weight_mode'] = 'binary'
    if kwargs['weight_mode'] == 'heat_kernel':
        if kwargs['metric'] != 'euclidean':
            kwargs['metric'] = 'euclidean'
        if 't' not in kwargs.keys():
            kwargs['t'] = 1
    elif kwargs['weight_mode'] == 'cosine':
        if kwargs['metric'] != 'cosine':
            kwargs['metric'] = 'cosine'

    # default fisher_score and reliefF mode are 'false'
    if 'fisher_score' not in kwargs.keys():
        kwargs['fisher_score'] = False
    if 'reliefF' not in kwargs.keys():
        kwargs['reliefF'] = False

    n_samples, n_features = np.shape(X)

    # choose 'knn' neighbor mode
    if kwargs['neighbor_mode'] == 'knn':
        k = kwargs['k']
        if kwargs['weight_mode'] == 'binary':
            if kwargs['metric'] == 'euclidean':
                # compute pairwise euclidean distances
                D = pairwise_distances(X)
                D **= 2
                # sort the distance matrix D in ascending order
                dump = np.sort(D, axis=1)
                idx = np.argsort(D, axis=1)
                # choose the k-nearest neighbors for each instance
                idx_new = idx[:, 0:k+1]
                G = np.zeros((n_samples*(k+1), 3))
                G[:, 0] = np.tile(np.arange(n_samples), (k+1, 1)).reshape(-1)
                G[:, 1] = np.ravel(idx_new, order='F')
                G[:, 2] = 1
                # build the sparse affinity matrix W
                W = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
                bigger = np.transpose(W) > W
                W = W - W.multiply(bigger) + np.transpose(W).multiply(bigger)
                return W

            elif kwargs['metric'] == 'cosine':
                # normalize the data first
                X_normalized = np.power(np.sum(X*X, axis=1), 0.5)
                for i in range(n_samples):
                    X[i, :] = X[i, :]/max(1e-12, X_normalized[i])
                # compute pairwise cosine distances
                D_cosine = np.dot(X, np.transpose(X))
                # sort the distance matrix D in descending order
                dump = np.sort(-D_cosine, axis=1)
                idx = np.argsort(-D_cosine, axis=1)
                idx_new = idx[:, 0:k+1]
                G = np.zeros((n_samples*(k+1), 3))
                G[:, 0] = np.tile(np.arange(n_samples), (k+1, 1)).reshape(-1)
                G[:, 1] = np.ravel(idx_new, order='F')
                G[:, 2] = 1
                # build the sparse affinity matrix W
                W = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
                bigger = np.transpose(W) > W
                W = W - W.multiply(bigger) + np.transpose(W).multiply(bigger)
                return W

        elif kwargs['weight_mode'] == 'heat_kernel':
            t = kwargs['t']
            # compute pairwise euclidean distances
            D = pairwise_distances(X)
            D **= 2
            # sort the distance matrix D in ascending order
            dump = np.sort(D, axis=1)
            idx = np.argsort(D, axis=1)
            idx_new = idx[:, 0:k+1]
            dump_new = dump[:, 0:k+1]
            # compute the pairwise heat kernel distances
            dump_heat_kernel = np.exp(-dump_new/(2*t*t))
            G = np.zeros((n_samples*(k+1), 3))
            G[:, 0] = np.tile(np.arange(n_samples), (k+1, 1)).reshape(-1)
            G[:, 1] = np.ravel(idx_new, order='F')
            G[:, 2] = np.ravel(dump_heat_kernel, order='F')
            # build the sparse affinity matrix W
            W = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
            bigger = np.transpose(W) > W
            W = W - W.multiply(bigger) + np.transpose(W).multiply(bigger)
            return W

        elif kwargs['weight_mode'] == 'cosine':
            # normalize the data first
            X_normalized = np.power(np.sum(X*X, axis=1), 0.5)
            for i in range(n_samples):
                    X[i, :] = X[i, :]/max(1e-12, X_normalized[i])
            # compute pairwise cosine distances
            D_cosine = np.dot(X, np.transpose(X))
            # sort the distance matrix D in ascending order
            dump = np.sort(-D_cosine, axis=1)
            idx = np.argsort(-D_cosine, axis=1)
            idx_new = idx[:, 0:k+1]
            dump_new = -dump[:, 0:k+1]
            G = np.zeros((n_samples*(k+1), 3))
            G[:, 0] = np.tile(np.arange(n_samples), (k+1, 1)).reshape(-1)
            G[:, 1] = np.ravel(idx_new, order='F')
            G[:, 2] = np.ravel(dump_new, order='F')
            # build the sparse affinity matrix W
            W = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
            bigger = np.transpose(W) > W
            W = W - W.multiply(bigger) + np.transpose(W).multiply(bigger)
            return W

    # choose supervised neighborMode
    elif kwargs['neighbor_mode'] == 'supervised':
        k = kwargs['k']
        # get true labels and the number of classes
        y = kwargs['y']
        label = np.unique(y)
        n_classes = np.unique(y).size
        # construct the weight matrix W in a fisherScore way, W_ij = 1/n_l if yi = yj = l, otherwise W_ij = 0
        if kwargs['fisher_score'] is True:
            W = lil_matrix((n_samples, n_samples))
            for i in range(n_classes):
                class_idx = (y == label[i])
                class_idx_all = (class_idx[:, np.newaxis] & class_idx[np.newaxis, :])
                W[class_idx_all] = 1.0/np.sum(np.sum(class_idx))
            return W

        # construct the weight matrix W in a reliefF way, NH(x) and NM(x,y) denotes a set of k nearest
        # points to x with the same class as x, a different class (the class y), respectively. W_ij = 1 if i = j;
        # W_ij = 1/k if x_j \in NH(x_i); W_ij = -1/(c-1)k if x_j \in NM(x_i, y)
        if kwargs['reliefF'] is True:
            # when xj in NH(xi)
            G = np.zeros((n_samples*(k+1), 3))
            id_now = 0
            for i in range(n_classes):
                class_idx = np.column_stack(np.where(y == label[i]))[:, 0]
                D = pairwise_distances(X[class_idx, :])
                D **= 2
                idx = np.argsort(D, axis=1)
                idx_new = idx[:, 0:k+1]
                n_smp_class = (class_idx[idx_new[:]]).size
                if len(class_idx) <= k:
                    k = len(class_idx) - 1
                G[id_now:n_smp_class+id_now, 0] = np.tile(class_idx, (k+1, 1)).reshape(-1)
                G[id_now:n_smp_class+id_now, 1] = np.ravel(class_idx[idx_new[:]], order='F')
                G[id_now:n_smp_class+id_now, 2] = 1.0/k
                id_now += n_smp_class
            W1 = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
            # when i = j, W_ij = 1
            for i in range(n_samples):
                W1[i, i] = 1
            # when x_j in NM(x_i, y)
            G = np.zeros((n_samples*k*(n_classes - 1), 3))
            id_now = 0
            for i in range(n_classes):
                class_idx1 = np.column_stack(np.where(y == label[i]))[:, 0]
                X1 = X[class_idx1, :]
                for j in range(n_classes):
                    if label[j] != label[i]:
                        class_idx2 = np.column_stack(np.where(y == label[j]))[:, 0]
                        X2 = X[class_idx2, :]
                        D = pairwise_distances(X1, X2)
                        idx = np.argsort(D, axis=1)
                        idx_new = idx[:, 0:k]
                        n_smp_class = len(class_idx1)*k
                        G[id_now:n_smp_class+id_now, 0] = np.tile(class_idx1, (k, 1)).reshape(-1)
                        G[id_now:n_smp_class+id_now, 1] = np.ravel(class_idx2[idx_new[:]], order='F')
                        G[id_now:n_smp_class+id_now, 2] = -1.0/((n_classes-1)*k)
                        id_now += n_smp_class
            W2 = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
            bigger = np.transpose(W2) > W2
            W2 = W2 - W2.multiply(bigger) + np.transpose(W2).multiply(bigger)
            W = W1 + W2
            return W

        if kwargs['weight_mode'] == 'binary':
            if kwargs['metric'] == 'euclidean':
                G = np.zeros((n_samples*(k+1), 3))
                id_now = 0
                for i in range(n_classes):
                    class_idx = np.column_stack(np.where(y == label[i]))[:, 0]
                    # compute pairwise euclidean distances for instances in class i
                    D = pairwise_distances(X[class_idx, :])
                    D **= 2
                    # sort the distance matrix D in ascending order for instances in class i
                    idx = np.argsort(D, axis=1)
                    idx_new = idx[:, 0:k+1]
                    n_smp_class = len(class_idx)*(k+1)
                    G[id_now:n_smp_class+id_now, 0] = np.tile(class_idx, (k+1, 1)).reshape(-1)
                    G[id_now:n_smp_class+id_now, 1] = np.ravel(class_idx[idx_new[:]], order='F')
                    G[id_now:n_smp_class+id_now, 2] = 1
                    id_now += n_smp_class
                # build the sparse affinity matrix W
                W = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
                bigger = np.transpose(W) > W
                W = W - W.multiply(bigger) + np.transpose(W).multiply(bigger)
                return W

            if kwargs['metric'] == 'cosine':
                # normalize the data first
                X_normalized = np.power(np.sum(X*X, axis=1), 0.5)
                for i in range(n_samples):
                    X[i, :] = X[i, :]/max(1e-12, X_normalized[i])
                G = np.zeros((n_samples*(k+1), 3))
                id_now = 0
                for i in range(n_classes):
                    class_idx = np.column_stack(np.where(y == label[i]))[:, 0]
                    # compute pairwise cosine distances for instances in class i
                    D_cosine = np.dot(X[class_idx, :], np.transpose(X[class_idx, :]))
                    # sort the distance matrix D in descending order for instances in class i
                    idx = np.argsort(-D_cosine, axis=1)
                    idx_new = idx[:, 0:k+1]
                    n_smp_class = len(class_idx)*(k+1)
                    G[id_now:n_smp_class+id_now, 0] = np.tile(class_idx, (k+1, 1)).reshape(-1)
                    G[id_now:n_smp_class+id_now, 1] = np.ravel(class_idx[idx_new[:]], order='F')
                    G[id_now:n_smp_class+id_now, 2] = 1
                    id_now += n_smp_class
                # build the sparse affinity matrix W
                W = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
                bigger = np.transpose(W) > W
                W = W - W.multiply(bigger) + np.transpose(W).multiply(bigger)
                return W

        elif kwargs['weight_mode'] == 'heat_kernel':
            G = np.zeros((n_samples*(k+1), 3))
            id_now = 0
            for i in range(n_classes):
                class_idx = np.column_stack(np.where(y == label[i]))[:, 0]
                # compute pairwise cosine distances for instances in class i
                D = pairwise_distances(X[class_idx, :])
                D **= 2
                # sort the distance matrix D in ascending order for instances in class i
                dump = np.sort(D, axis=1)
                idx = np.argsort(D, axis=1)
                idx_new = idx[:, 0:k+1]
                dump_new = dump[:, 0:k+1]
                t = kwargs['t']
                # compute pairwise heat kernel distances for instances in class i
                dump_heat_kernel = np.exp(-dump_new/(2*t*t))
                n_smp_class = len(class_idx)*(k+1)
                G[id_now:n_smp_class+id_now, 0] = np.tile(class_idx, (k+1, 1)).reshape(-1)
                G[id_now:n_smp_class+id_now, 1] = np.ravel(class_idx[idx_new[:]], order='F')
                G[id_now:n_smp_class+id_now, 2] = np.ravel(dump_heat_kernel, order='F')
                id_now += n_smp_class
            # build the sparse affinity matrix W
            W = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
            bigger = np.transpose(W) > W
            W = W - W.multiply(bigger) + np.transpose(W).multiply(bigger)
            return W

        elif kwargs['weight_mode'] == 'cosine':
            # normalize the data first
            X_normalized = np.power(np.sum(X*X, axis=1), 0.5)
            for i in range(n_samples):
                X[i, :] = X[i, :]/max(1e-12, X_normalized[i])
            G = np.zeros((n_samples*(k+1), 3))
            id_now = 0
            for i in range(n_classes):
                class_idx = np.column_stack(np.where(y == label[i]))[:, 0]
                # compute pairwise cosine distances for instances in class i
                D_cosine = np.dot(X[class_idx, :], np.transpose(X[class_idx, :]))
                # sort the distance matrix D in descending order for instances in class i
                dump = np.sort(-D_cosine, axis=1)
                idx = np.argsort(-D_cosine, axis=1)
                idx_new = idx[:, 0:k+1]
                dump_new = -dump[:, 0:k+1]
                n_smp_class = len(class_idx)*(k+1)
                G[id_now:n_smp_class+id_now, 0] = np.tile(class_idx, (k+1, 1)).reshape(-1)
                G[id_now:n_smp_class+id_now, 1] = np.ravel(class_idx[idx_new[:]], order='F')
                G[id_now:n_smp_class+id_now, 2] = np.ravel(dump_new, order='F')
                id_now += n_smp_class
            # build the sparse affinity matrix W
            W = csc_matrix((G[:, 2], (G[:, 0], G[:, 1])), shape=(n_samples, n_samples))
            bigger = np.transpose(W) > W
            W = W - W.multiply(bigger) + np.transpose(W).multiply(bigger)
            return W


# ------------------------------- intrinsic dimensionality ------------------------------

#Maximum Likelihood Estimation of Intrinsic Dimension
#by E. Levina and P. J. Bickel
def mle(dists):
    n, k = dists.shape
    k -= 1
    
    return k / np.sum(np.log(dists[:,k].reshape(n,1) / dists), axis = 1)


# ------------------------------- fuzzy c-means (SCFS) ----------------------------------

def _cmeans_initialization(X, n_samples, n_clusters):
    fuzz = optional_import("skfuzzy", "scikit-fuzzy", "SCFS")
    cntr, Y, u0, d, jm, p, fpc = fuzz.cluster.cmeans(X.transpose(), n_clusters, 1.0005, error=0.0001, maxiter=300, init=None)
    Y = np.transpose(Y)

    G = np.zeros((n_samples, n_clusters), dtype=np.float64)

    for i in range(n_samples):
        for j in range(n_clusters):
            G[i, j] = (Y[i, j] / np.sqrt(np.sum(Y[:, j])))

    return G


# --------------------------- eigen and graph helpers (SOGFS, LLSRFS) --------------------

def _eig_general(a, k):
    """The original _eig_lastk (np.linalg.eig, all eigenpairs)."""
    e_vals, e_vecs = np.linalg.eig(a)
    e_vals, e_vecs = np.real(e_vals), np.real(e_vecs)
    order = np.argsort(e_vals)
    return e_vecs[:, order[:k]], e_vals[order]


def _eig_lastk(a, k, n_values=None, vectors=True):
    """k eigenvectors of the smallest eigenvalues of max(a, a') and its n_values smallest
    eigenvalues (ascending)."""
    a = np.maximum(a, a.T)
    if SOLVER == "eig":
        return _eig_general(a, k)
    hi = max(k, n_values or 0) - 1
    if vectors:
        vals, vecs = eigh(a, subset_by_index=[0, hi], overwrite_a=True, check_finite=False, driver="evr")
        return vecs[:, :k], vals
    vals = eigh(a, eigvals_only=True, subset_by_index=[0, hi], overwrite_a=True, check_finite=False, driver="evr")
    return None, vals


def _eigh_sym_smallest(a_sym, k):
    """k smallest eigenvectors of an already symmetric matrix (a_sym is overwritten)."""
    if SOLVER == "eig":
        return _eig_general(a_sym, k)[0]
    _, vecs = eigh(a_sym, subset_by_index=[0, k - 1], overwrite_a=True, check_finite=False, driver="evr")
    return vecs


def _estimateReg(distx, k):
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


def _EProjSimplex_new(v, k=1):
    """min 1/2 ||x - v||^2 s.t. x >= 0, 1'x = k. Same arithmetic as the original, with numpy's
    min / count / sum instead of Python's built-in min() and sum() over numpy arrays."""
    ft = 1
    n = v.shape[0]
    v1 = np.zeros(n)
    v0 = v - np.mean(v) + k / n
    vmin = np.min(v0)
    if vmin < 0:
        f = 1
        lambda_m = 0
        while abs(f) > 10e-10:
            v1 = v0 - lambda_m
            posidx = v1 > 0
            npos = np.count_nonzero(posidx)
            g = -npos
            f = np.sum(v1[posidx]) - k
            lambda_m = lambda_m - f / g
            ft += 1
            if ft > 100:
                return np.maximum(v1, 0)
        return np.maximum(v1, 0)
    return v0


def _local_structure_learning(k, alpha, dist_x, dist_f, islocal):
    n_sample = dist_x.shape[0]
    s = np.zeros((n_sample, n_sample))
    idx = np.argsort(dist_x) if islocal else None  # the sort is only needed for islocal
    all_idx = np.arange(n_sample)
    for i_smp in range(n_sample):
        idx_a0 = idx[i_smp, 1:k + 1] if islocal else all_idx
        ad = -(dist_x[i_smp, idx_a0] + dist_f[i_smp, idx_a0]) / (2 * alpha)
        s[i_smp, idx_a0] = _EProjSimplex_new(ad)
    return (s + s.T) / 2


def _apply_inverse(U, dvec, B):
    """(U U' + diag(dvec))^-1 B; n x n (Woodbury) form when U has more rows than columns."""
    p, n = U.shape
    if p <= n:
        A = U @ U.T
        A[np.diag_indices(p)] += dvec
        return np.linalg.solve(A, B)
    Dinv = 1.0 / dvec
    DU = Dinv[:, None] * U
    DB = Dinv[:, None] * B
    K = U.T @ DU
    K[np.diag_indices(n)] += 1.0
    return DB - DU @ np.linalg.solve(K, U.T @ DB)


def _double_center(M):
    """H M H with H = I - 11'/n."""
    return M - M.mean(axis=0, keepdims=True) - M.mean(axis=1, keepdims=True) + M.mean()


# --------------------- MATLAB-toolbox helpers and Stiefel solver (BLUFS) -----------------

def normalize_rows(A):
    """NormalizeFea(fea, 1): every row to unit norm."""
    return A * (np.maximum(1e-14, np.sum(A ** 2, axis=1)) ** -0.5)[:, None]


def eu_dist2(a, b=None, sqrt=True):
    """EuDist2: rows are samples."""
    aa = np.sum(a * a, axis=1)
    if b is None:
        D = aa[:, None] + aa[None, :] - 2 * a @ a.T
        D[D < 0] = 0
        if sqrt:
            D = np.sqrt(D)
        return np.maximum(D, D.T)
    bb = np.sum(b * b, axis=1)
    D = aa[:, None] + bb[None, :] - 2 * a @ b.T
    D[D < 0] = 0
    return np.sqrt(D) if sqrt else D


def construct_w_knn_heat(fea, k, t):
    """constructW with NeighborMode 'KNN', WeightMode 'HeatKernel', bSelfConnected 0."""
    n = fea.shape[0]
    dist = eu_dist2(fea, fea, sqrt=False)
    idx = np.argsort(dist, axis=1, kind="stable")[:, :k + 1]  # = repeated min() in MATLAB
    vals = np.exp(-np.take_along_axis(dist, idx, axis=1) / (2 * t ** 2))
    W = sp.csr_matrix((vals.ravel(), (np.repeat(np.arange(n), k + 1), idx.ravel())), shape=(n, n)).toarray()
    np.fill_diagonal(W, 0)
    return np.maximum(W, W.T)


def gaussian_kernel_rows(A, sigma):
    """HH.m: row-normalised Gaussian kernel of the rows of A."""
    P = np.exp(-eu_dist2(A) ** 2 / (2 * sigma ** 2))
    return P / P.sum(axis=1, keepdims=True)


def pairwise_sq(A):
    """eta(i, j) = ||A(:, i) - A(:, j)||^2 for the columns of A."""
    s = np.sum(A * A, axis=0)
    E = s[:, None] + s[None, :] - 2 * A.T @ A
    E[E < 0] = 0
    return E


def laplacian(P):
    LL = np.diag(P.sum(axis=0)) - P  # sum(P) in MATLAB = column sums
    return (LL + LL.T) / 2


def stop_pencf(fun, X, maxit, gtol=1e-8, xtol=1e-15, init_stepsize=1e-2,
               max_stepsize=1000.0, min_stepsize=0.0):
    """stop_pencf.m with the options of OptimizeY.m: ABB step size, no line search,
    automatic penalty parameter, default projection, post-orthonormalisation."""
    n, p = X.shape
    I = np.eye(p)
    fvalue, gradf = fun(X)
    beta = max(min(0.5 * np.linalg.norm(gradf) / p, 1e10), 1e-10)
    Lam = X.T @ gradf
    Lam = 0.5 * (Lam + Lam.T)
    XX = X.T @ X
    Grad = gradf - X @ (Lam - beta * (XX - I))
    kkts_init = np.linalg.norm(gradf - X @ Lam)
    viol_kkt, viol_con = [kkts_init], [np.linalg.norm(XX - I)]
    proj = lambda Z: Z * min(1.0001 * (np.sqrt(p) / np.linalg.norm(Z)), 1)
    D = Grad_Y = None
    for jj in range(2, maxit + 1):
        X_pre = X
        if jj < 3:
            stepsize = init_stepsize
        elif jj % 2 == 0:
            stepsize = abs(np.linalg.norm(D) ** 2 / np.sum(Grad_Y * D))
        else:
            stepsize = abs(np.sum(Grad_Y * D) / np.linalg.norm(Grad_Y) ** 2)
        stepsize = max(min_stepsize, min(abs(stepsize), max_stepsize))
        X = X - stepsize * Grad
        # safe_proj
        esti = (np.linalg.norm(stepsize * Lam) + 1) * viol_con[-1]
        if esti > 0.5:
            X = np.linalg.solve((X.T @ X + I).T, (2 * X).T).T  # 2 X / (X'X + I)
        elif esti > 0.1:
            X = X @ (1.5 * I - 0.5 * (X.T @ X))
        X = proj(X)
        XX = X.T @ X
        D = X - X_pre
        fvalue, gradf = fun(X)
        Lam = X.T @ gradf
        Lam = 0.5 * (Lam + Lam.T)
        Grad_p = Grad
        Grad_tmp = gradf - X @ Lam
        Grad = gradf - X @ (Lam - beta * (XX - I))
        Grad_Y = Grad - Grad_p
        viol_kkt.append(np.linalg.norm(Grad_tmp))
        viol_con.append(np.linalg.norm(XX - I))
        if viol_kkt[-1] < gtol * kkts_init or np.linalg.norm(D) < xtol or viol_kkt[-1] > 1e12:
            break
    # post_orth
    if p > 0.5 * n:
        U, _, Vt = np.linalg.svd(X, full_matrices=False)
        return U @ Vt
    ev, V = np.linalg.eigh(X.T @ X)
    return X @ (V @ np.diag(np.sqrt(1 / ev)) @ V.T)
