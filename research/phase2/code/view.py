"""Offline HTML with native radio controls. No external assets or JavaScript."""

from html import escape

from atlas import ROOT, R
from common import read_csv


def menu(items, slots, title, desc):
    tags = []
    for i, (key, label) in enumerate(items):
        tags.append(
            f'<input id="{key}" type="radio" name="{items[0][0]}" {"checked" if i == 0 else ""}><label for="{key}">{label}</label>'
        )
    css = "".join(f"#{key}:checked ~ .{key}{{display:block}}" for key, _ in items)
    return (
        f"<section><h2>{title}</h2><p>{desc}</p><style>{css}</style>"
        + "".join(tags)
        + "".join(slots)
        + "</section>"
    )


def bars(key, rows, scale):
    tags = []
    for name, ratio, info in rows:
        delta = 100 * (ratio - 1)
        pct = min(48, abs(delta) * scale)
        left = 50 - pct if delta < 0 else 50
        tags.append(
            f'<div class="line" title="{escape(info)}"><b>{escape(name)}</b><div class="track"><i class="{"slow" if delta < 0 else "fast"}" style="left:{left:.3f}%;width:{pct:.3f}%"></i></div><em>{ratio:.4f}×</em></div>'
        )
    return f'<div class="plot {key}">' + "".join(tags) + "</div>"


def main():
    effects = [r for r in read_csv(R / "effects.csv") if r["scan"] == "0"]
    games = read_csv(R / "games_summary.csv")
    ctrl = read_csv(R / "controls.csv")
    ps = [
        ("speed", "全形状"),
        ("m8", "M = 8"),
        ("m128", "M = 128"),
        ("m1024", "M = 1024"),
        ("path_gain", "入口分派估计"),
    ]
    view = menu(
        ps,
        [
            bars(
                key,
                [
                    (
                        f"d{r['p']}",
                        float(r[key]),
                        f"U1 {float(r['u1']):.3f} μs · U3 {float(r['u3']):.3f} μs · {r['label']}",
                    )
                    for r in effects
                ],
                1.85 if key != "path_gain" else 9.6,
            )
            for key, _ in ps
        ],
        "01　同一个动作在哪些结构上反转",
        "全形状与单形状展示历史 U1 延时除以 U3 延时。入口分派用首种子选路，再用另外两个种子相对同父本最佳统一配置估计。",
    )
    choices = [
        ("n1", "1 次"),
        ("n2", "2 次"),
        ("n3", "3 次"),
        ("n4", "4 次"),
        ("wall_3", "3 秒"),
        ("wall_5", "5 秒"),
        ("tokens_1000", "千 Token"),
    ]
    labels = {
        "compiler": "静态信息",
        "blind": "按需",
        "menu": "合法菜单",
        "paired": "自动配对",
        "high": "高推理 4k",
        "long": "高推理 16k",
        "batch": "单批",
        "abs": "绝对值",
        "abs_adv": "绝对值 + 提示",
        "delta": "差值",
        "delta_adv": "差值 + 提示",
    }
    slots = []
    for k, _ in choices:
        n = int(k[1:]) if k.startswith("n") else 3 if k == "wall_3" else 4
        series = [
            (labels[z["mode"]], float(z[k]), f"{z['games']} 局，{z['bad']} 次无效响应")
            for z in games
        ]
        series.extend(
            (label, float(ctrl[n - 1][f]), "确定规则或组合枚举期望")
            for f, label in [
                ("random", "均匀随机"),
                ("randomX", "随机父本组合"),
                ("leader", "领先者优先"),
            ]
        )
        slots.append(bars(k, series, 3.1))
    view += menu(
        choices,
        slots,
        "02　组合决策的预算曲线",
        "五个匿名父本，首种子选赢家。相对 U1 领先者的留出加速。时间按实付 API 和历史均摊 GPU 估计，假定已预编译。千 Token 含缓存输入，仍限制四次候选。",
    )
    strings = []
    for r in read_csv(R / "causal.csv"):
        picked = set(r["parents"].split())
        outside = set(r["outside"].split())
        blocks = "".join(
            f"""<span class="cell {"out" if x["p"] in outside else "yes" if x["p"] in picked else "no"}">{x["p"]}</span>"""
            for x in effects
        )
        strings.append(
            f"""<div class="history"><b>{r["policy"]}</b><div>{blocks}</div><em>漏 {r["misses"]} 个</em></div>"""
        )
    view += (
        "<section><h2>03　哪些结构获得了额外评测</h2><p>按归档顺序。深绿为购买，蓝色为超出已测特征范围后追加，灰色为放弃。编号为父本，warm 为固定预热次数，cover 为范围外必测。</p>"
        + "".join(strings)
        + "</section>"
    )
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ForgeKernel · 结构与配置</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:980px;padding:26px 16px 60px;background:#f1f4f1;color:#162c32;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}header{padding:18px 10px}small{letter-spacing:.16em;color:#147360}h1{font-size:clamp(28px,5vw,46px);line-height:1.25;margin:14px 0}h2{font-size:21px;margin:0}section{background:white;border:1px solid #dae4df;border-radius:16px;padding:clamp(12px,3vw,30px);margin:16px 0}p{color:#476168;font-size:15px}input{position:absolute;opacity:0}label{display:inline-block;padding:5px 10px;background:#f1f5f4;border-radius:7px;cursor:pointer;margin:2px 5px 4px 0;font-size:14px}input:checked+label{color:white;background:#173c43}input:focus-visible+label{outline:3px solid #43a7bb}.line,.history{display:grid;grid-template-columns:minmax(96px,20%) 1fr 77px;align-items:center;font-size:14px;padding:5px 0}.plot{margin-top:15px;display:none}.line:hover{background:#f3faf6}.track{background:#f2f5f3;position:relative;height:14px;border-radius:4px}.track:before{content:"";position:absolute;left:50%;width:1px;height:100%;background:#637f81}i{position:absolute;height:100%;border-radius:3px}.fast,.yes{background:#138576}.slow{background:#ce622e}em{text-align:right;font-style:normal}.cell{font-size:12px;display:inline-block;width:8%;min-width:22px;text-align:center;color:white;border-right:1px solid white}.out{background:#305ba6}.no{background:#e7eeee;color:#567}footer{font-size:14px;color:#476168}
</style><header><small>FORGEKERNEL　 /　02　 ·　H200</small><h1>配置改变了哪些优化决策？</h1><p>点击选项切换视角。绿色向右表示提速，橙色向左表示变慢。中心线为 1×，不同面板的尺度不同。</p></header>"""
    (ROOT / "explore.html").write_text(
        html
        + view
        + "<footer>仅使用既有 H200 计时，结合本阶段实编译与模型请求。不同输入种子共享同一模型家族，比较范围与不确定性见阶段报告。</footer></html>"
    )


if __name__ == "__main__":
    main()
