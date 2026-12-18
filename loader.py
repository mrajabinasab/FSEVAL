import os
import scipy.io
import scipy.sparse
import pandas as pd

# pandas < 3 reads many floats one unit in the last place off unless asked for round-trip
# parsing; pandas 3 parses exactly by default (and deprecates the option).
_EXACT = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}


def read_csv_exact(path, **kwargs):
    """pd.read_csv with every float read back exactly as written."""
    return pd.read_csv(path, **_EXACT, **kwargs)


def _dense(a):
    return a.toarray() if scipy.sparse.issparse(a) else a


def load_dataset(dataset_name, data_dir="datasets", verbose=True):
    """
    Loads a dataset from either a .mat file or two .csv files (X and y).

    .mat format expected:
        - {dataset_name}.mat with keys 'X' and 'Y'
    CSV format expected (each with a header row):
        - {dataset_name}_X.csv
        - {dataset_name}_y.csv

    Returns (X, y), or (None, None) if the dataset cannot be loaded.
    """
    X, y, messages = _load(dataset_name, data_dir)
    if verbose:
        for msg in messages:
            print(msg)
    return X, y


def _load(dataset_name, data_dir):
    """Load without printing. Returns (X, y, messages); X and y are None on failure."""
    messages = []

    # 1. Try loading from .mat file first
    mat_path = os.path.join(data_dir, f"{dataset_name}.mat")
    if os.path.exists(mat_path):
        try:
            try:  # sparse arrays (not matrices) where SciPy offers the choice; both are densified
                mat_data = scipy.io.loadmat(mat_path, spmatrix=False)
            except TypeError:
                mat_data = scipy.io.loadmat(mat_path)
            if "X" in mat_data and "Y" in mat_data:
                X, y, msg = _validate(_dense(mat_data["X"]), _dense(mat_data["Y"]).ravel(), dataset_name)
                messages.append(msg)
                if X is not None:
                    return X, y, messages
            else:
                messages.append(f"SKIPPING {dataset_name}: .mat file missing 'X' or 'Y' keys.")
        except Exception as e:
            messages.append(f"FAILED to process .mat for {dataset_name}: {e}")

    # 2. Try loading from .csv files if .mat doesn't exist or failed
    csv_x_path = os.path.join(data_dir, f"{dataset_name}_X.csv")
    csv_y_path = os.path.join(data_dir, f"{dataset_name}_y.csv")
    if os.path.exists(csv_x_path) and os.path.exists(csv_y_path):
        try:
            X = read_csv_exact(csv_x_path).to_numpy()
            y = read_csv_exact(csv_y_path).to_numpy().ravel()
            X, y, msg = _validate(X, y, dataset_name)
            messages.append(msg)
            if X is not None:
                return X, y, messages
        except Exception as e:
            messages.append(f"FAILED to process CSV for {dataset_name}: {e}")

    if not messages:
        messages.append(f"No .mat or .csv pair found for '{dataset_name}' in {data_dir}")
    return None, None, messages


def _shape(dataset_name, data_dir):
    """(n_samples, n_features) of a dataset without loading its values, or None.
    .mat: the header of variable X (scipy.io.whosmat); .csv: data lines and header columns."""
    mat_path = os.path.join(data_dir, f"{dataset_name}.mat")
    if os.path.exists(mat_path):
        try:
            shapes = {name: shape for name, shape, _ in scipy.io.whosmat(mat_path)}
            if "X" in shapes and len(shapes["X"]) == 2:
                return tuple(int(v) for v in shapes["X"])
        except Exception:
            pass
    csv_path = os.path.join(data_dir, f"{dataset_name}_X.csv")
    if os.path.exists(csv_path):
        try:
            with open(csv_path, "rb") as fh:
                n_features = fh.readline().count(b",") + 1
                n_lines, last = 0, b"\n"
                for block in iter(lambda: fh.read(1 << 24), b""):
                    n_lines += block.count(b"\n")
                    last = block[-1:]
            return n_lines + (last != b"\n"), n_features
        except OSError:
            pass
    return None


def _validate(X, y, name):
    """Validate dimensions and shapes. Returns (X, y, message); X and y are None if invalid."""
    if X.ndim != 2:
        return None, None, f"SKIPPING {name}: 'X' is not 2D (shape: {X.shape})."
    if X.shape[0] != y.shape[0]:
        return None, None, f"SKIPPING {name}: Sample mismatch. X: {X.shape[0]}, y: {y.shape[0]}"
    return X, y, f"Successfully loaded '{name}' | X: {X.shape} | y: {y.shape}"
