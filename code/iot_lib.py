# -*- coding: utf-8 -*-
"""
iot_lib.py — 物联网数据集适配层（Edge-IIoTset / MedSec-25）+ ProofSOM 协议构件。
- profile(): 数据画像（已用于确认映射）
- load 管线: 哈希分层切分(可复现) + 采样 + inline 序列化 + 类型化请求构造
- ExCon 特征化 featurize_iot()
"""
import csv, hashlib, json, math, os, random, collections

EDGE_PATH = "Edge-IIoTset dataset/ML-EdgeIIoT-dataset.csv"
MEDSEC_PATH = "MedSec-25 IoMT Cybersecurity Dataset/MedSec-25.csv"

SPLIT_SEED = 1234          # 池/评估侧哈希切分种子（全局固定，与 ExCon seed 无关）
POOL_FRAC = 0.7
TRUNC = 40                 # 长字符串截断
BENIGN_FRAC = 0.37         # 评估集 benign 固定占比（对抗类不平衡）
NOVEL_QUOTA = 0.10         # novel 占评估集比例（用户确认 10%）

# ---------- 数据集元信息 ----------

EDGE_COARSE = {
    "Normal": "normal",
    "DDoS_UDP": "DDoS", "DDoS_ICMP": "DDoS", "DDoS_HTTP": "DDoS", "DDoS_TCP": "DDoS",
    "MITM": "MITM",
    "SQL_injection": "injection", "XSS": "injection", "Uploading": "injection",
    "Ransomware": "malware", "Backdoor": "malware",
    "Password": "brute-force",
    "Vulnerability_scanner": "scanning", "Port_Scanning": "scanning",
    "Fingerprinting": "scanning",
}
EDGE_NOVEL_TYPES = {"Fingerprinting", "Uploading"}
EDGE_CATS = ["normal", "DDoS", "MITM", "injection", "malware", "brute-force", "scanning"]
MEDSEC_CATS = ["Benign", "Reconnaissance", "Initial access", "Exfiltration",
               "Lateral movement"]
MEDSEC_DROP = {"Flow ID", "Src IP", "Dst IP", "Timestamp"}

CIC_CATS = ["benign", "dns_spoof", "dos_udp", "recon_port", "mirai_udp",
            "ddos_http", "bruteforce", "xss"]
TON_CATS = ["normal", "backdoor", "ddos", "dos", "injection", "password",
            "ransomware", "scanning", "xss", "mitm"]
NBA_COARSE = {
    "benign": "benign",
    "gafgyt.combo": "gafgyt", "gafgyt.junk": "gafgyt", "gafgyt.scan": "gafgyt",
    "gafgyt.tcp": "gafgyt", "gafgyt.udp": "gafgyt",
    "mirai.ack": "mirai", "mirai.scan": "mirai", "mirai.syn": "mirai",
    "mirai.udp": "mirai", "mirai.udpplain": "mirai",
}
NBA_CATS = ["benign", "gafgyt", "mirai"]

# 数据集注册表
DS = {
    "edge": {"path": EDGE_PATH, "n_feat": 61, "label_idx": 62,
             "coarse": EDGE_COARSE, "novel": EDGE_NOVEL_TYPES, "cats": EDGE_CATS,
             "benign": "normal", "split": "hash", "enc": "utf-8"},
    "medsec": {"path": MEDSEC_PATH, "drop": MEDSEC_DROP, "label_col": "Label",
               "coarse": None, "novel": set(), "cats": MEDSEC_CATS,
               "benign": "Benign", "split": "hash", "enc": "utf-8"},
    "cic": {"pool_path": "CIC-IoT-2023/train.csv", "eval_path": "CIC-IoT-2023/test.csv",
            "n_feat": 19, "label_col": "label", "coarse": None,
            "novel": {"bruteforce", "xss"}, "cats": CIC_CATS, "benign": "benign",
            "split": "official", "enc": "utf-8"},
    "ton": {"path": "TON_IoT/train_test_network.csv", "n_feat": 42, "label_col": "type",
            "coarse": None, "novel": {"mitm", "ransomware"}, "cats": TON_CATS,
            "benign": "normal", "split": "hash", "enc": "utf-8-sig"},
    "nba": {"glob": "N-BaIoT/*.csv", "n_feat": 115, "label_from_file": True,
            "coarse": NBA_COARSE, "novel": {"gafgyt.junk", "mirai.udpplain"},
            "cats": NBA_CATS, "benign": "benign", "split": "hash", "enc": "utf-8"},
}

CATEGORY_DESCRIPTIONS = {
    "normal": "Benign device and service traffic without attack behavior.",
    "DDoS": "Volumetric denial-of-service floods over UDP, ICMP, HTTP, or TCP.",
    "MITM": "Man-in-the-middle interception of session traffic.",
    "injection": "Injection attacks: SQL injection, XSS, and malicious uploads.",
    "malware": "Malware activity: ransomware and backdoor channels.",
    "brute-force": "Credential brute-force attempts such as password guessing.",
    "scanning": "Reconnaissance scanning: port scans, vulnerability scans, fingerprinting.",
    "Benign": "Normal IoMT device and service traffic.",
    "Reconnaissance": "Scanning and fingerprinting to discover devices and services.",
    "Initial access": "Credential attacks and malformed protocol packets to gain entry.",
    "Exfiltration": "Data theft from medical devices, e.g., over MQTT.",
    "Lateral movement": "Exploiting vulnerabilities to pivot between devices.",
    "benign": "Benign IoT device traffic.",
    "dns_spoof": "DNS spoofing replies that redirect or poison name resolution.",
    "dos_udp": "UDP-based denial of service floods.",
    "recon_port": "Port scanning and host reconnaissance.",
    "mirai_udp": "Mirai botnet UDP flood traffic.",
    "ddos_http": "HTTP-based distributed denial of service.",
    "bruteforce": "Brute-force credential guessing attempts.",
    "xss": "Cross-site scripting injection attacks.",
    "backdoor": "Backdoor command and control channels.",
    "ddos": "Distributed denial-of-service floods.",
    "dos": "Denial-of-service floods.",
    "password": "Password-based brute-force or credential attacks.",
    "ransomware": "Ransomware infection and encryption activity.",
    "mitm": "Man-in-the-middle traffic interception.",
    "gafgyt.combo": "Gafgyt/BASHLITE botnet combined flood attack.",
    "gafgyt.junk": "Gafgyt botnet junk-data flood.",
    "gafgyt.scan": "Gafgyt botnet network scanning.",
    "gafgyt.tcp": "Gafgyt botnet TCP flood.",
    "gafgyt.udp": "Gafgyt botnet UDP flood.",
    "mirai.ack": "Mirai botnet ACK flood.",
    "mirai.scan": "Mirai botnet network scanning.",
    "mirai.syn": "Mirai botnet SYN flood.",
    "mirai.udp": "Mirai botnet UDP flood.",
    "mirai.udpplain": "Mirai botnet plain-UDP flood.",
    "gafgyt": "Gafgyt/BASHLITE botnet traffic of any attack variant.",
    "mirai": "Mirai botnet traffic of any attack variant.",
}


def dataset_meta(ds):
    """兼容旧调用: (path, features_override, coarse, novel, cats, ...)。"""
    m = DS[ds]
    return (m.get("path", m.get("pool_path", "")), None, m["coarse"], m["novel"],
            m["cats"], m.get("n_feat", 0), m.get("label_idx", -1),
            m.get("label_col", ""))


def _read_header(ds):
    m = DS[ds]
    if ds == "nba":
        import glob, re
        files = sorted(glob.glob(os.path.join(m["glob"].split("/")[0], "*.csv")))
        files = [fp for fp in files
                 if re.match(r"^\d+\.(benign|gafgyt\..+|mirai\..+)\.csv$",
                             os.path.basename(fp))]
        with open(files[0], encoding=m["enc"], errors="replace", newline="") as f:
            return next(csv.reader(f))
    path = m.get("path", m.get("pool_path", ""))
    with open(path, encoding=m["enc"], errors="replace", newline="") as f:
        return next(csv.reader(f))


_PLAN = {}


def plan(ds):
    """列计划缓存: {'names': 特征名, 'keep_idx': 保留列下标, 'label_idx': 标签列下标}。"""
    if ds in _PLAN:
        return _PLAN[ds]
    m = DS[ds]
    hdr = _read_header(ds)
    if ds == "medsec":
        keep = [c for c in hdr[:83] if c not in MEDSEC_DROP]
        hmap = {c: i for i, c in enumerate(hdr[:83])}
        p = {"names": keep, "keep_idx": [hmap[c] for c in keep], "label_idx": hdr.index("Label")}
    elif "label_col" in m:
        li = hdr.index(m["label_col"])
        nf = m["n_feat"]
        p = {"names": [c.lstrip("\ufeff") for c in hdr[:nf]],
             "keep_idx": list(range(nf)), "label_idx": li}
    else:  # edge / nba
        nf = m["n_feat"]
        p = {"names": hdr[:nf], "keep_idx": list(range(nf)),
             "label_idx": m.get("label_idx", -1)}
    _PLAN[ds] = p
    return p


def feature_names(ds):
    """返回用作流量特征与证据空间的字段名列表。"""
    return list(plan(ds)["names"])


def split_of(idx):
    """哈希分层: 返回 'pool' 或 'eval'（novel 行永远进 eval，由调用方处理）。"""
    h = int(hashlib.md5(f"{SPLIT_SEED}:{idx}".encode()).hexdigest(), 16)
    return "pool" if (h % 10) < 7 else "eval"


def iter_rows(ds):
    """逐行产出 (idx, row_list, side)。side 仅 official 切分时给出 'pool'/'eval'。"""
    m = DS[ds]
    if ds == "nba":
        import glob, re
        files = sorted(glob.glob(os.path.join(m["glob"].split("/")[0], "*.csv")))
        files = [fp for fp in files
                 if re.match(r"^\d+\.(benign|gafgyt\..+|mirai\..+)\.csv$",
                             os.path.basename(fp))]
        idx = 0
        for fp in files:
            fname = os.path.basename(fp)[:-4]  # e.g. "1.gafgyt.udp"
            with open(fp, encoding=m["enc"], errors="replace", newline="") as f:
                r = csv.reader(f)
                next(r)
                for row in r:
                    yield idx, row, fname
                    idx += 1
        return
    if ds == "cic":
        idx = 0
        for side, path in (("pool", m["pool_path"]), ("eval", m["eval_path"])):
            with open(path, encoding=m["enc"], errors="replace", newline="") as f:
                r = csv.reader(f)
                next(r)
                for row in r:
                    yield idx, row, side
                    idx += 1
        return
    with open(m["path"], encoding=m["enc"], errors="replace", newline="") as f:
        r = csv.reader(f)
        next(r)
        for i, row in enumerate(r):
            yield i, row, None


def row_to_flow(ds, idx, row, side=None):
    """CSV 行 → flow dict（与 nsl_lib 同 schema: features/category/label/attack/novel）。"""
    m = DS[ds]
    p = plan(ds)
    novel_types = m["novel"]
    coarse = m["coarse"]
    if ds == "edge":
        feats = [v.strip() for v in row[0:61]]
        atype = row[p["label_idx"]].strip()
        cat = coarse.get(atype, "normal")
        novel = atype in novel_types
        return {"idx": idx, "features": feats, "category": cat, "label": atype,
                "attack": atype != "Normal", "novel": novel}
    if ds == "nba":
        feats = [v.strip() for v in row[:m["n_feat"]]]
        tname = side  # 文件名 e.g. "1.gafgyt.udp"
        atype = tname.split(".", 1)[1]  # "gafgyt.udp" / "benign"
        cat = coarse.get(atype, atype) if coarse else atype
        return {"idx": idx, "features": feats, "category": cat, "label": atype,
                "attack": cat != "benign", "novel": atype in novel_types}
    # medsec / cic / ton: label_col 给出类别
    feats = []
    for c in p["keep_idx"]:
        v = row[c].strip() if c < len(row) else ""
        if v.lower() == "nan":
            v = "0"
        feats.append(v)
    li = p["label_idx"]
    lab = row[li].strip() if li < len(row) else m["benign"]
    cat = coarse.get(lab, lab) if coarse else lab
    novel = lab in novel_types
    return {"idx": idx, "features": feats, "category": cat, "label": lab,
            "attack": cat != m["benign"], "novel": novel}


def build_index(ds):
    """pass A: 返回 {'pool': {cat: [idx]}, 'eval': {cat: [idx]}, 'eval_novel': [idx]}。
    结果缓存到 ix_{ds}.json（大文件数据集避免重复扫描）。"""
    cache = f"ix_{ds}.json"
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    m = DS[ds]
    official = m["split"] == "official"
    idx_pool = collections.defaultdict(list)
    idx_eval = collections.defaultdict(list)
    eval_novel = []
    for idx, row, side in iter_rows(ds):
        f = row_to_flow(ds, idx, row, side)
        if f["novel"]:
            eval_novel.append(idx)
            idx_eval[f["category"]].append(idx)
        else:
            if official:
                s = side
            else:
                s = split_of(idx)
            (idx_pool if s == "pool" else idx_eval)[f["category"]].append(idx)
    out = {"pool": dict(idx_pool), "eval": dict(idx_eval), "eval_novel": eval_novel}
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def pick_eval(ds, n, seed, benign_frac=BENIGN_FRAC, novel_quota=NOVEL_QUOTA):
    """返回评估集采样索引列表（不读行）。"""
    m = DS[ds]
    cats = m["cats"]
    ben_cat = m["benign"]
    rng = random.Random(seed)
    ix = build_index(ds)
    n_benign = round(n * benign_frac)
    n_novel = round(n * novel_quota) if m["novel"] else 0
    ben_idx = ix["eval"].get(ben_cat, [])
    pick_ben = rng.sample(ben_idx, min(n_benign, len(ben_idx)))
    pick_novel = []
    if n_novel and ix["eval_novel"]:
        pick_novel = rng.sample(ix["eval_novel"], min(n_novel, len(ix["eval_novel"])))
    n_novel = len(pick_novel)
    n_known_atk = n - len(pick_ben) - n_novel
    atk_cats = [c for c in cats if c != ben_cat]
    novel_set = set(ix["eval_novel"])
    atk_pool = {c: [i for i in ix["eval"].get(c, []) if i not in novel_set]
                for c in atk_cats}
    tot = sum(len(atk_pool[c]) for c in atk_cats)
    counts = {}
    assigned = 0
    for c in atk_cats:
        counts[c] = round(n_known_atk * len(atk_pool[c]) / tot) if tot else 0
        assigned += counts[c]
    counts[atk_cats[0]] += n_known_atk - assigned
    pick_atk = []
    for c in atk_cats:
        pool = atk_pool[c]
        rng.shuffle(pool)
        pick_atk.extend(pool[:counts[c]])
    picks = pick_ben + pick_novel + pick_atk
    rng.shuffle(picks)
    return picks


def pick_dev(ds, seed=7, n_benign=100, n_attack=100):
    """返回 dev 池采样索引列表（不读行）。"""
    rng = random.Random(seed)
    ix = build_index(ds)
    m = DS[ds]
    ben_cat = m["benign"]
    ben_idx = ix["pool"].get(ben_cat, [])
    atk_idx = []
    for c in m["cats"]:
        if c != ben_cat:
            atk_idx.extend(ix["pool"].get(c, []))
    pick = rng.sample(ben_idx, min(n_benign, len(ben_idx))) + \
        rng.sample(atk_idx, min(n_attack, len(atk_idx)))
    rng.shuffle(pick)
    return pick


def sample_eval(ds, n, seed, benign_frac=BENIGN_FRAC, novel_quota=NOVEL_QUOTA):
    """评估集采样（读行）。"""
    picks = pick_eval(ds, n, seed, benign_frac, novel_quota)
    rows = {i: f for i, f in _collect(ds, set(picks))}
    return [rows[i] for i in picks]


def sample_dev(ds, seed=7, n_benign=100, n_attack=100):
    """dev 池采样（读行）。"""
    picks = pick_dev(ds, seed, n_benign, n_attack)
    rows = {i: f for i, f in _collect(ds, set(picks))}
    return [rows[i] for i in picks]


def _collect(ds, wanted):
    for idx, row, side in iter_rows(ds):
        if idx in wanted:
            yield idx, row_to_flow(ds, idx, row, side)


def serialize_flow(flow, ds, inline=True, trunc=TRUNC):
    """inline=True: 'f=v,f=v,...'; 值 strip 后截断 trunc 字符。
    flow 可以是 flow dict({'features': [...]}) 或原始特征值列表。"""
    names = plan(ds)["names"]
    feats = flow["features"] if isinstance(flow, dict) else flow
    if len(names) != len(feats):
        names = [f"f{i}" for i in range(len(feats))]
    if inline:
        return ",".join(f"{n}={v[:trunc]}" for n, v in zip(names, feats))
    return ",".join(v[:trunc] for v in feats)


def build_request(flow, examples, ds, include_label=False, inline=True):
    """两问协议（Jev-IDS）: is_attack + category。"""
    meta = dataset_meta(ds)
    cats = meta[4]
    state = {
        "task": ("You are a network intrusion detector for IoT traffic. Classify the flow "
                 "under test using its ordered feature values and the labeled examples."),
        "category_descriptions": {c: CATEGORY_DESCRIPTIONS.get(c, c) for c in cats},
        "flows": {"under_test": serialize_flow(flow, ds, inline)},
        "examples": [{"values": serialize_flow(e["values"], ds, inline),
                      "category": e["category"]} for e in examples],
    }
    if include_label:
        state["_debug_label"] = flow["label"]
    return {
        "state": state,
        "questions": {
            "is_attack": {"type": "noul", "instructions": "Is this flow an attack?"},
            "category": {"type": "choice",
                         "instructions": "Which traffic category does this flow belong to?",
                         "criteria": {c: CATEGORY_DESCRIPTIONS.get(c, c) for c in cats}},
        },
    }


def build_request_qev(flow, examples, ds, include_label=False, inline=True):
    """三问协议: 追加 evidence choice，答案空间 = 全部特征字段。"""
    req = build_request(flow, examples, ds, include_label, inline)
    names = feature_names(ds)
    req["questions"]["evidence"] = {
        "type": "choice",
        "instructions": "Which feature fields support your verdict on this flow?",
        "criteria": {f: f for f in names},
    }
    return req


# ---------- ExCon 特征化 ----------

def _safe_float(s):
    try:
        x = float(s)
    except (ValueError, TypeError):
        return 0.0
    if x != x or abs(x) > 1e12:  # NaN/inf/极端值
        return 0.0
    return x


def featurize_iot(rows, names, num_thresh=0.95, max_card=64, n_buckets=8):
    """混合字段 → 数值向量: 数值列 z-score(裁剪±10), 低基数列 one-hot, 高基数列哈希桶。
    返回 {row_idx: vec}。"""
    import numpy as np
    n = len(rows)
    cols = list(range(len(names)))
    num_cols, cat_cols = [], []
    for c in cols:
        ok = 0
        for r in rows:
            try:
                float(r["features"][c])
                ok += 1
            except (ValueError, TypeError):
                pass
        (num_cols if ok / n >= num_thresh else cat_cols).append(c)
    # 数值统计
    mean = {}
    std = {}
    for c in num_cols:
        vals = [_safe_float(r["features"][c]) for r in rows]
        mean[c] = float(np.mean(vals))
        std[c] = float(np.std(vals)) or 1.0
    # 类别字典
    cat_map = {}
    for c in cat_cols:
        cnt = collections.Counter(r["features"][c] for r in rows)
        if len(cnt) <= max_card:
            cat_map[c] = {v: i for i, v in enumerate(cnt)}
        else:
            cat_map[c] = None  # 哈希桶
    vecs = {}
    for r in rows:
        v = []
        for c in num_cols:
            x = _safe_float(r["features"][c])
            z = (x - mean[c]) / std[c]
            v.append(max(-10.0, min(10.0, z)))  # clip 防极端值溢出
        for c in cat_cols:
            raw = r["features"][c]
            m = cat_map[c]
            if m is not None:
                one = [0.0] * len(m)
                one[m.get(raw, 0)] = 1.0
                v.extend(one)
            else:
                h = int(hashlib.md5(raw.encode()).hexdigest(), 16) % n_buckets
                one = [0.0] * n_buckets
                one[h] = 1.0
                v.extend(one)
        vecs[r["idx"]] = v
    return vecs, num_cols, cat_cols


# ---------- 数据画像（保留） ----------

def profile(path, label_cols=None):
    """数据画像。"""
    n = 0
    n_empty_all = collections.Counter()
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        r = csv.reader(f)
        hdr = next(r)
        for row in r:
            n += 1
            for i, v in enumerate(row):
                if v.strip() == "" or v.lower() in ("nan", "none", "null", "inf"):
                    n_empty_all[i] += 1
    if label_cols is None:
        label_candidates = [h for h in hdr if h.lower() in
                            ("attack_type", "attack_label", "label", "class", "type", "y")]
    else:
        label_candidates = label_cols
    classes = {}
    for lc in label_candidates:
        if lc not in hdr:
            continue
        idx = hdr.index(lc)
        cnt = collections.Counter()
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                if idx < len(row):
                    cnt[row[idx].strip()] += 1
        classes[lc] = dict(cnt.most_common(50))
    print(f"\n== {os.path.basename(path)} ==")
    print(f"rows: {n}, cols: {len(hdr)}")
    for lc, cnt in classes.items():
        print(f"  -- {lc} --")
        for k, v in cnt.items():
            print(f"     {v:>10,d}  {k}")
    return {"rows": n, "cols": len(hdr), "header": hdr, "classes": classes}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--labels", default=None)
    args = ap.parse_args()
    profile(args.path, args.labels.split(",") if args.labels else None)
