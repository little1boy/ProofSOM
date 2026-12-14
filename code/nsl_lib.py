# -*- coding: utf-8 -*-
"""nsl_lib.py — 最小兼容层（按调用点还原，非原始实现）

原始 nsl_lib.py 随 E 盘丢失，会话记录中只出现过调用点，没有读到文件内容。
本文件只补齐论文三数据集主实验真正会走到的接口，即 sweep_iot.py 用到的
load_examples_from_file，其余属于 NSL-KDD 早期探索线的接口仅作占位，
一调用就明确报错，避免静默返回错误结果。
"""

import json


def load_examples_from_file(path):
    """读取参考示例清单。

    契约由两处调用点共同确定。select_examples.py 用 json.dump(examples) 写出，
    每条形如 {"values": [...], "category": "DoS"}；sweep_iot.py 取 len(examples)
    后整体传给 iot_lib.build_request，后者按 e["values"] 与 e["category"] 取值。

    同时接受纯数组与 {"examples": [...]} 两种包裹形式，缺字段时直接报错，
    不做静默修补。
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("examples", [])
    if not isinstance(data, list):
        raise ValueError("示例清单应为数组，实际为 %s" % type(data).__name__)
    for i, e in enumerate(data):
        if not isinstance(e, dict) or "values" not in e or "category" not in e:
            raise ValueError("第 %d 条示例缺少 values 或 category 字段" % i)
    return data


def _missing(name):
    raise NotImplementedError(
        "nsl_lib.%s 属于 NSL-KDD 早期探索线，原始实现未恢复，"
        "论文三数据集主实验不依赖该接口" % name
    )


# ---- NSL-KDD 早期线占位，calibrate.py 与 intervention.py 会引用 ----
FEATURES = []          # 原文为 NSL 特征名列表，未恢复


def load_nsl(*a, **k):
    _missing("load_nsl")


def sample_eval(*a, **k):
    _missing("sample_eval")


def sample_examples(*a, **k):
    _missing("sample_examples")


def build_request(*a, **k):
    _missing("build_request")


def build_request_qev(*a, **k):
    _missing("build_request_qev")


def compute_novel(*a, **k):
    _missing("compute_novel")


def ece_from(*a, **k):
    _missing("ece_from")
