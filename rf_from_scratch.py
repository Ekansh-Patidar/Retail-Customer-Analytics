"""Random forest implemented from scratch (NumPy only).

Everything implemented from scratch is here:
  * DecisionTree   - CART tree, Gini impurity, *random feature sub-sampling at
                     every split* (max_features), max_depth, min_samples_leaf.
  * RandomForest   - bootstrap sampling of rows for every tree, majority-vote
                     aggregation (ties broken by the averaged leaf class
                     probabilities, then by the smallest class index -> fully
                     deterministic), out-of-bag (OOB) predictions and accuracy.
The forest stores the bootstrap mask of every tree, so OOB predictions for any
prefix of the trees (first n trees) can be computed without re-training; this
is what makes the "accuracy vs. number of trees" experiment cheap.
"""
import numpy as np


# --------------------------------------------------------------------------- #
# Decision tree
# --------------------------------------------------------------------------- #
class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "proba", "n")

    def __init__(self, proba, n):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.proba = proba        # class distribution in this node (leaf value)
        self.n = n


class DecisionTree:
    """CART classification tree with random feature sub-sampling at each split."""

    def __init__(self, max_depth=None, min_samples_leaf=1, max_features="sqrt",
                 min_samples_split=2, random_state=None):
        self.max_depth = np.inf if max_depth is None else max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    # -- helpers ------------------------------------------------------------ #
    def _n_features_to_try(self, p):
        mf = self.max_features
        if mf is None or mf == "all":
            return p
        if mf == "sqrt":
            return max(1, int(np.sqrt(p)))
        if mf == "log2":
            return max(1, int(np.log2(p)))
        if isinstance(mf, float):
            return max(1, int(mf * p))
        return max(1, min(int(mf), p))

    @staticmethod
    def _gini_from_counts(counts):
        """counts: (..., K) -> Gini impurity along the last axis."""
        tot = counts.sum(axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(tot > 0, counts / tot, 0)
        return 1.0 - (p ** 2).sum(axis=-1)

    def _best_split(self, X, Y, rng):
        """Y is one-hot (n, K).  Returns (feature, threshold, gain) or None."""
        n, p = X.shape
        k = self._n_features_to_try(p)
        feats = rng.choice(p, size=k, replace=False)        # random sub-sampling
        parent_counts = Y.sum(axis=0)
        parent_gini = self._gini_from_counts(parent_counts)
        best = (None, None, 0.0)
        msl = self.min_samples_leaf
        for f in feats:
            x = X[:, f]
            order = np.argsort(x, kind="stable")
            xs, Ys = x[order], Y[order]
            left_counts = np.cumsum(Ys, axis=0)[:-1]          # split after i
            right_counts = parent_counts - left_counts
            n_left = np.arange(1, n)
            n_right = n - n_left
            valid = (xs[1:] != xs[:-1]) & (n_left >= msl) & (n_right >= msl)
            if not valid.any():
                continue
            g = (n_left * self._gini_from_counts(left_counts)
                 + n_right * self._gini_from_counts(right_counts)) / n
            g = np.where(valid, g, np.inf)
            i = int(np.argmin(g))
            gain = parent_gini - g[i]
            if gain > best[2] + 1e-12:
                best = (int(f), float((xs[i] + xs[i + 1]) / 2.0), float(gain))
        return best if best[0] is not None else None

    def _grow(self, X, Y, depth, rng):
        n = X.shape[0]
        counts = Y.sum(axis=0)
        node = _Node(counts / n, n)
        if (depth >= self.max_depth or n < self.min_samples_split
                or n < 2 * self.min_samples_leaf or counts.max() == n):
            return node
        split = self._best_split(X, Y, rng)
        if split is None:
            return node
        f, t, _ = split
        mask = X[:, f] <= t
        node.feature, node.threshold = f, t
        node.left = self._grow(X[mask], Y[mask], depth + 1, rng)
        node.right = self._grow(X[~mask], Y[~mask], depth + 1, rng)
        return node

    # -- public API --------------------------------------------------------- #
    def fit(self, X, y, classes=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y) if classes is None else np.asarray(classes)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)   # one-hot
        rng = np.random.default_rng(self.random_state)
        self.root_ = self._grow(X, Y, 0, rng)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty((X.shape[0], len(self.classes_)))
        # iterative traversal, vectorised by node
        stack = [(self.root_, np.arange(X.shape[0]))]
        while stack:
            node, idx = stack.pop()
            if node.feature is None or len(idx) == 0:
                out[idx] = node.proba
                continue
            go_left = X[idx, node.feature] <= node.threshold
            stack.append((node.left, idx[go_left]))
            stack.append((node.right, idx[~go_left]))
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def depth(self):
        def d(node):
            return 0 if node.feature is None else 1 + max(d(node.left), d(node.right))
        return d(self.root_)

    def n_leaves(self):
        def c(node):
            return 1 if node.feature is None else c(node.left) + c(node.right)
        return c(self.root_)


# --------------------------------------------------------------------------- #
# Random forest
# --------------------------------------------------------------------------- #
class RandomForest:
    """Bagging of DecisionTree objects with per-split random feature sub-sampling."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1,
                 max_features="sqrt", random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def get_params(self, deep=True):
        return dict(n_estimators=self.n_estimators, max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    max_features=self.max_features, random_state=self.random_state)

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = X.shape[0]
        self.classes_ = np.unique(y)
        self.y_train_ = y
        rng = np.random.default_rng(self.random_state)
        self.trees_, self.oob_masks_ = [], []
        for _ in range(self.n_estimators):
            boot = rng.integers(0, n, size=n)                     # bootstrap rows
            oob = np.ones(n, dtype=bool)
            oob[boot] = False
            tree = DecisionTree(max_depth=self.max_depth,
                                min_samples_leaf=self.min_samples_leaf,
                                max_features=self.max_features,
                                random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[boot], y[boot], classes=self.classes_)
            self.trees_.append(tree)
            self.oob_masks_.append(oob)
        self.oob_masks_ = np.array(self.oob_masks_)
        # cache per-tree OOB probabilities on the training rows (for OOB score)
        self._oob_proba_ = np.zeros((self.n_estimators, n, len(self.classes_)))
        for t, (tree, oob) in enumerate(zip(self.trees_, self.oob_masks_)):
            if oob.any():
                self._oob_proba_[t, oob] = tree.predict_proba(X[oob])
        return self

    # -- aggregation -------------------------------------------------------- #
    def _aggregate(self, probas):
        """probas: (T, n, K) per-tree class distributions -> predicted class index.
        Majority vote over the trees' argmax; ties broken by mean probability,
        then by the smallest class index (deterministic, label-order independent
        up to the final fallback which is essentially never reached)."""
        T = probas.shape[0]
        votes = np.zeros(probas.shape[1:])
        hard = probas.argmax(axis=2)                     # (T, n)
        for t in range(T):
            votes[np.arange(votes.shape[0]), hard[t]] += 1
        mean_p = probas.mean(axis=0)
        score = votes + mean_p * 1e-3                    # tiny tie-breaking term
        return score.argmax(axis=1), votes / T, mean_p

    def predict_proba(self, X, n_trees=None):
        X = np.asarray(X, dtype=float)
        trees = self.trees_[:n_trees] if n_trees else self.trees_
        probas = np.stack([t.predict_proba(X) for t in trees])
        _, vote_frac, _ = self._aggregate(probas)
        return vote_frac

    def predict(self, X, n_trees=None):
        X = np.asarray(X, dtype=float)
        trees = self.trees_[:n_trees] if n_trees else self.trees_
        probas = np.stack([t.predict_proba(X) for t in trees])
        idx, _, _ = self._aggregate(probas)
        return self.classes_[idx]

    def oob_predict(self, n_trees=None):
        """OOB prediction of every training row using only the trees for which
        the row was out of bag (first n_trees trees if given).  Rows that were
        never OOB (possible for tiny n_trees) get NaN probabilities -> excluded."""
        T = n_trees or self.n_estimators
        masks = self.oob_masks_[:T]                      # (T, n)
        probas = self._oob_proba_[:T]                    # (T, n, K)
        n, K = probas.shape[1:]
        votes = np.zeros((n, K))
        hard = probas.argmax(axis=2)
        for t in range(T):
            m = masks[t]
            votes[np.flatnonzero(m), hard[t, m]] += 1
        cnt = masks.sum(axis=0)                          # trees voting per row
        mean_p = probas.sum(axis=0) / np.maximum(cnt, 1)[:, None]
        score = votes + mean_p * 1e-3
        pred = self.classes_[score.argmax(axis=1)]
        covered = cnt > 0
        return pred, covered, votes / np.maximum(cnt, 1)[:, None]

    def oob_score(self, n_trees=None):
        pred, covered, _ = self.oob_predict(n_trees)
        return float(np.mean(pred[covered] == self.y_train_[covered]))
