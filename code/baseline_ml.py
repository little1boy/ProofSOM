# -*- coding: utf-8 -*-
"""
baseline_ml.py — P0 传统 ML 基线（RF + XGBoost）。
与 ProofSOM 完全相同的协议：
- 同一哈希切分（split seed 1234, 7:3）
- 训练数据 = 训练侧候选池（每类 cap 1000, 采样 seed 13, 去重）——与参考塑形管线看到的数据一致
- 评估 = 同一 200 流测试集（seed 7, 74 benign + 126 attack, 20 novel 配额）
- 任务 = 二分类攻击检测（attack vs benign），报告 P/R/F1/FPR + novel recall
特征化与 iot_lib.featurize_iot 同规则（数值 z-score clip±10；低基数 one-hot；高基数哈希桶），
统计量在池上拟合、测试集上变换。
"""
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iot_lib as I

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_ml_results.json")
CAP = 1000


class Featurizer:
    """池上拟合、测试上变换的混合字段特征化（与 iot_lib 同规则）。"""

    def __init__(self, rows, names, num_thresh=0.95, max_card=64, n_buckets=8):
        self.names = names
        n = len(rows)
        self.num_cols, self.cat_cols = [], []
        for c in range(len(names)):
            ok = 0
            for r in rows:
                try:
                    float(r["features"][c]); ok += 1
                except (ValueError, TypeError):
                    pass
            (self.num_cols if ok / n >= num_thresh else self.cat_cols).append(c)
        self.mean, self.std = {}, {}
        for c in self.num_cols:
            vals = [self._f(r["features"][c]) for r in rows]
            self.mean[c] = float(np.mean(vals))
            self.std[c] = float(np.std(vals)) or 1.0
        self.cat_map = {}
        for c in self.cat_cols:
            cnt = collections.Counter(r["features"][c] for r in rows)
            self.cat_map[c] = ({v: i for i, v in enumerate(cnt)}
                               if len(cnt) <= max_card else None)

    @staticmethod
    def _f(s):
        try:
            x = float(s)
        except (ValueError, TypeError):
            return 0.0
        if x != x or abs(x) > 1e12:
            return 0.0
        return x

    def transform(self, rows):
        X = []
        for r in rows:
            v = []
            for c in self.num_cols:
                z = (self._f(r["features"][c]) - self.mean[c]) / self.std[c]
                v.append(max(-10.0, min(10.0, z)))
            for c in self.cat_cols:
                raw = r["features"][c]
                m = self.cat_map[c]
                if m is not None:
                    one = [0.0] * len(m)
                    one[m.get(raw, 0)] = 1.0
                    v.extend(one)
                else:
                    h = int(hashlib_md5(raw) % 8)
                    one = [0.0] * 8
                    one[h] = 1.0
                    v.extend(one)
            X.append(v)
        return np.array(X, dtype=np.float32)


def hashlib_md5(s):
    import hashlib
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def pool_rows(ds, seed=13):
    rng = __import__("random").Random(seed)
    ix = I.build_index(ds)
    cats = I.dataset_meta(ds)[4]
    picks = set()
    for c in cats:
        idxs = ix["pool"].get(c, [])
        if len(idxs) > CAP:
            idxs = rng.sample(idxs, CAP)
        picks |= set(idxs)
    rows = {i: f for i, f in I._collect(ds, picks)}
    rows = [rows[i] for i in sorted(picks)]
    seen, dedup = set(), []
    for r in rows:
        k = tuple(r["features"])
        if k not in seen:
            seen.add(k); dedup.append(r)
    return dedup


def metrics(y_true, p_attack, novel_flags, theta=0.5):
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, p_attack):
        pred = p >= theta
        if t and pred: tp += 1
        elif t: fn += 1
        elif pred: fp += 1
        else: tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    n_nov = sum(novel_flags)
    n_hit = sum(1 for t, p, nv in zip(y_true, p_attack, novel_flags) if nv and p >= theta)
    return {"P": round(prec, 4), "R": round(rec, 4), "F1": round(f1, 4),
            "FPR": round(fpr, 4), "novel": f"{n_hit}/{n_nov}",
            "novel_recall": round(n_hit / n_nov, 4) if n_nov else None}


def main():
    results = {}
    for ds in ["edge", "medsec", "ton"]:
        print(f"\n=== {ds} ===", flush=True)
        names = I.feature_names(ds)
        pool = pool_rows(ds)
        test = I.sample_eval(ds, 200, 7)
        print(f"pool={len(pool)}  test={len(test)}", flush=True)

        fz = Featurizer(pool, names)
        Xp = fz.transform(pool)
        yp = np.array([1 if r["attack"] else 0 for r in pool])
        Xt = fz.transform(test)
        yt = np.array([1 if r["attack"] else 0 for r in test])
        nov = [bool(r.get("novel")) for r in test]

        row = {}
        for name, model in [
            ("RF", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)),
            ("XGB", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                  subsample=0.8, colsample_bytree=0.8,
                                  tree_method="hist", n_jobs=-1, random_state=42,
                                  verbosity=0)),
        ]:
            model.fit(Xp, yp)
            p = model.predict_proba(Xt)[:, 1]
            m = metrics(yt, p, nov)
            row[name] = m
            print(f"  {name}: P={m['P']} R={m['R']} F1={m['F1']} FPR={m['FPR']} novel={m['novel']}",
                  flush=True)
        results[ds] = row

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nsaved:", OUT)


if __name__ == "__main__":
    main()
