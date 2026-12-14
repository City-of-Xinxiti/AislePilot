"""Fixed dialogues. The last items of each bucket form the held-out split."""

import json

CATEGORIES = [
    ("麦克风", "microphone"),
    ("吉他", "guitar"),
    ("洗面奶", "cleanser"),
    ("制冰机", "ice maker"),
    ("耳机", "headphones"),
    ("咖啡机", "coffee maker"),
    ("洗发水", "shampoo"),
    ("吉他支架", "guitar stand"),
    ("香水", "perfume"),
    ("化妆刷", "makeup brush"),
    ("口红", "lipstick"),
    ("护发素", "conditioner"),
    ("吉他弦", "guitar strings"),
    ("架子鼓", "drum"),
    ("咖啡滤纸", "coffee filter"),
]
SCENES = [
    "想买个麦克风，平时打游戏，偶尔录歌",
    "刚开始学弹唱，想买把吉他",
    "敏感肌想换洗面奶",
    "想给家里添台制冰机",
    "通勤为主偶尔运动，耳机怎么选",
    "办公室想放台咖啡机",
    "头发容易出油，想换洗发水",
    "租房想买个吉他支架",
    "上班想喷点淡香水",
    "化妆新手想买一套刷子",
    "日常通勤想买支口红",
    "染发后想选护发素",
    "第一次自己换吉他弦",
    "想给孩子买架子鼓",
    "手冲咖啡想买滤纸",
]
ATTRS = [
    "wireless",
    "black",
    "fragrance free",
    "portable",
    "bluetooth",
    "stainless steel",
    "fragrance free",
    "adjustable",
    "alcohol free",
    "portable",
]


def step(text, action="search_products", **expected):
    return {"text": text, "actions": action.split("|"), **expected}


def tasks():
    rows = []
    for i, (cn, en) in enumerate(CATEGORIES):

        def add(group, *turns, i=i):
            rows.append(
                {
                    "id": f"{group}-{i + 1:02}",
                    "group": group,
                    "split": "dev"
                    if i
                    < (
                        10
                        if group in ("search", "clarify")
                        else 11
                        if group in ("modify", "budget")
                        else 7
                    )
                    else "holdout",
                    "turns": list(turns),
                }
            )

        query = f"帮我找几款{cn}" if i % 2 == 0 else f"Show me {en} options"
        initial = step(query, category=en, cards=True)
        add("clarify", step(SCENES[i], "clarify", question=True, cards=False))
        add("search", initial)
        add(
            "modify",
            step(f"找评分至少4分的{cn}", rating=4, category=en),
            step("改成至少3.5分，按评分从高到低", rating=3.5, sort="rating_desc", category=en),
        )
        price = 50 + 10 * i
        if i % 3 == 0:
            add(
                "budget",
                step(
                    f"找{cn}，预算{price}",
                    "clarify|search_products",
                    price=price,
                    currency=None,
                    question=True,
                    cards=False,
                    no_tools=True,
                ),
                step("美元", price=price, currency="USD", category=en),
            )
        elif i % 3 == 1:
            add(
                "budget",
                step(f"找{price}美元以内的{cn}", price=price, currency="USD"),
                step("预算改为80美元", price=80, currency="USD"),
            )
        else:
            add(
                "budget",
                step(f"找{price}元以内的{cn}", price=price, currency="CNY"),
                step("取消预算限制，给我看商品", price=None, currency=None, category=en),
            )
        if i >= 10:
            continue
        attr = ATTRS[i]
        exclude = i in (1, 4, 9)
        add(
            "constraint",
            step(
                f"Find {en}, {'exclude' if exclude else 'must have'} {attr}",
                category=en,
                attribute=attr,
                exclude=exclude,
            ),
        )
        index = 1 if i % 2 == 0 else 2
        add("detail", initial, step(f"第{index}款有哪些特点？", "get_product", index=index))
        add("empty", step(f"找{cn}，型号 ZXQNONEXIST{i}ZZ，必须完全匹配型号", cards=False))
        new = CATEGORIES[(i + 3) % len(CATEGORIES)]
        if i % 2:
            add("switch", initial, step(f"换个话题，帮我搜{new[0]}", category=new[1], new=True))
        else:
            add(
                "switch",
                initial,
                step("第9件怎么样？", "get_product|clarify", cards=False, no_tools=True),
            )
    return rows


if __name__ == "__main__":
    print("\n".join(json.dumps(row, ensure_ascii=False) for row in tasks()))
