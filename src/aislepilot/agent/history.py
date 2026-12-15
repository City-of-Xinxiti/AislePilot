"""Resolve ordinals against displayed batches, retaining original source identity."""

import re

from aislepilot.memory.store import ProductRef
from aislepilot.schemas.catalog import Product

NUMBER = r"[一二三四五六七八九十]|\d+"
REF = re.compile(
    rf"(?P<batch>最开始|最早|最初|上一批|上批|这批|这一批|本批|第(?:{NUMBER})批)?(?:推荐)?(?:的)?第(?P<n>{NUMBER})(?:款|个|件|台|把|支)"
)


def ordinal(n):
    return int(n) if n.isdecimal() else "一二三四五六七八九十".index(n) + 1


def remember(state, products):
    if products:
        state.batches.append([ProductRef.of(p) for p in products])


def resolve(state, text):
    if not state.batches or not re.search("最开始|最早|最初|上一批|上批|第.+?批|这一批|这批", text):
        return None
    products = []
    current = len(state.batches) - 1
    batch = current
    for m in REF.finditer(text):
        name = m["batch"]
        if name:
            if name.startswith("最"):
                batch = 0
            elif name.startswith("上"):
                batch = current - 1
            elif name.startswith("第"):
                batch = ordinal(name[1:-1]) - 1
            else:
                batch = current
        elif re.search(r"和|跟|对比", text[: m.start()]):
            batch = current
        i = ordinal(m["n"]) - 1
        if not 0 <= batch < len(state.batches) or not 0 <= i < len(state.batches[batch]):
            return []
        ref = state.batches[batch][i]
        product = Product(
            title=ref.title,
            product_id=ref.product_id,
            source=dict(dataset=ref.dataset, record_id=ref.record_id),
        )
        if product not in products:
            products.append(product)
    if not products:
        alone = re.search(r"上一批|上批|最开始|最初|最早|第(" + NUMBER + r")批", text)
        if alone and re.search("看|比较|对比|找回|有哪些|详情|推荐的", text):
            i = (
                current - 1
                if alone[0].startswith("上")
                else ordinal(alone[1]) - 1
                if alone[1]
                else 0
            )
            if not 0 <= i < len(state.batches):
                return []
            return [
                Product(
                    title=r.title,
                    product_id=r.product_id,
                    source=dict(dataset=r.dataset, record_id=r.record_id),
                )
                for r in state.batches[i]
            ]
    return products or None
