"""Readable Chinese views of four real, prepared requests. The English wire is linked unchanged."""
from html import escape
import json
from pathlib import Path
from statistics import median

from replay_v6 import OUTPUT, read, write

TEXT = {
  8:("双罐","同一个起点，为什么两次都放不进去？",
     "机器人要把字母汤和番茄酱都放进篮子。先盯住 P02 的第一罐。两个策略都把字母汤提了起来。当前父策略走到放置时，还没有可用于选点的篮底几何；第 4 轮的旧候选则已经看过篮子。它们停在了放置程序的不同位置。",
     "父策略在第 177 步调用放置，当场返回，消耗 0 个动作。单件落点数是 null，意思是这一步还没有算出数量。旧候选在同一起点第 175 步测出 17 个单件落点，同时要求给下一罐留位。没有找到满足间距的组合，运输也没有开始。另一个公开起点 P05 的旧候选也测出 17 个。17 是可供一件物体尝试的位置数。",
     "看历史列里的 R04，再对照两组 P02 图片。DeepSeek 可以追问“是否测过篮底”“是否要求为下一件留空间”。计数本身还不能回答哪一条轨迹能安全卸货。这里的 R08 是拟发送提示的时间点，里面只装此前可见的结果。"),
  6:("黑碗","机械臂升了 20 毫米，碗跟上了吗？",
     "机器人要找出盘子与小陶碗之间的黑碗，再把黑碗放到盘上。夹爪上升，可以由机器人自身测到。碗有没有跟着走，需要相机对同一只碗前后两次的位置进行测量。",
     "父策略在 P01 抬手 20.2 mm，碗升了 15.5 mm，抓取得到确认。P05 抬手 20.3 mm，碗只升了 14.3 mm，停在接触阶段。P06、P07 分别测到 13.5、13.4 mm。碗缘核验会检查 15 mm 量级的共同上升，还要检查接触、桌面支撑与运动是否一致。P05 松爪安全检查也拒绝了开爪。",
     "P01 的提起测量发生在第 44 步，保存的两次相机曝光是第 65、77 步；P05 有第 45 步的现场图。请用日志比较毫米数，用图片看场景。P01 在第 77 步已经触发官方成功，程序来不及确认松手，终局持物状态仍是未知。历史中的 R02 提过调高试提、改抓位，旧系统拒收了格式，策略效果没有实测。"),
  9:("单罐","一次放置失败，手臂的两个动作花在哪里？",
     "这里只有一罐字母汤。当前父策略 P02 在第 128 步把罐头提起 16.5 mm，紧接着尝试放置。首个网格里可落一件的位置为 0。程序在这一调用中没有发出动作。",
     "第 5 轮旧候选先读标签、再看篮子。P02 第 147 步已经有 13 个单件候选，它还要求给下一件预留空间。这次放置调用到第 195 步才结束，花了 2 个动作，仍未启动运输。下一次放置所记录的首个网格为 0。旧候选在 P04 的首个网格则为 19 个。两次观测之间场景和视角都可能改变。",
     "同一段历史还记录了 6 次罐头的 recover_grasp 调用，每次 0 个动作、0 次清除。共享工具说明写明这个独立恢复工具只处理黑碗。把“调用过几次”“实际动过几次”和“完成过几次”分开，模型才能检查补丁里的备用分支。"),
  10:("抽屉","同样收到拒绝，有时机械臂已经动过了",
      "任务是打开中层抽屉。P01 有一条成功的参考轨迹。以固定柜体为参照，在第 67、77、87、98 步，手柄相对起点依次外移 18.8、54.2、94.2、132.3 mm；第 100 步触发官方成功。随后松爪核验缺失，过程记录保留在 S4。",
      "P02 在第 91 步测得外移 17.9 mm，第 131 步不能重新验证柜体与手柄的附着关系。它耗费 6 个动作才返回。P02 的现场图与 P01 成功过程的图分开摆放，可分别查看固定相机和腕部视角。",
      "第 3 轮旧候选把请求拉程从 18 cm 改为 14 cm，同时修改了接近参数。此前公开起点上的 1 次官方完成消失，无法把原因单独归于拉程。第 7 轮 P06 的三次尝试依次花了 1、1、3 个动作。因此模型若想只重试“原地就被拒”的调用，回执里的宏动作数和状态都值得读取。")
}
TITLE = "V6｜DeepSeek 实际会收到什么"
STYLE = """*{box-sizing:border-box}html{background:#f2f4f1;color:#172924;font:17px/1.65 'Source Sans 3','Microsoft YaHei UI',sans-serif}body{margin:0}main{max-width:1060px;margin:auto;background:#fff;padding:44px clamp(18px,4vw,55px) 54px;min-height:100vh}a{color:#095f60;text-underline-offset:.19em;overflow-wrap:anywhere}nav{display:flex;flex-wrap:wrap;gap:.6rem 1.4rem;border-bottom:1px solid #d5dfd9;padding-bottom:13px;font-size:.88rem}h1{font-size:clamp(1.9rem,4vw,2.8rem);line-height:1.22;letter-spacing:-.04em;margin:1.1em 0 .65em}h2{font-size:1.45rem;margin:1.8em 0 .5em}h3{font-size:1.06rem;margin:1.2em 0 .4em}p{max-width:84ch;margin:.65em 0}small,.muted,figcaption{color:#4c615a}strong{color:#173e38}.callout{border-left:4px solid #287a6c;background:#edf6f2;padding:12px 16px;border-radius:3px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.9rem;margin:10px 0 20px}td,th{padding:6px 9px;border-bottom:1px solid #dfe6e1;vertical-align:top;text-align:left}th{background:#f1f5f2;color:#2d5149}.gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;height:auto;display:block;background:#d9dcd9;border-radius:3px}figcaption{font-size:.8rem;margin-top:4px}details{margin:.8em 0;border:1px solid #d9e2dc;border-radius:4px;padding:.65em 1em}summary{cursor:pointer;color:#175953;font-weight:650}pre{white-space:pre-wrap;word-break:break-word;background:#f4f6f3;padding:12px;font:13px/1.5 Consolas,monospace}code{font: .85em Consolas,monospace}.cards{display:grid;grid-template-columns:1fr 1fr;gap:10px}.cards>a{display:block;background:#f1f5f2;padding:14px;text-decoration:none;border-bottom:2px solid #659a86}.cards a span{display:block;font-size:.88rem;color:#34534b}footer{margin-top:38px;border-top:1px solid #d9dfdb;padding-top:16px;color:#465c53;font-size:.86rem}@media(max-width:650px){.gallery{grid-template-columns:repeat(2,minmax(0,1fr))}.cards{grid-template-columns:1fr}main{padding-top:20px}}@media print{html{background:white}main{max-width:none;padding:0}nav{display:none}.gallery{break-inside:avoid}details{break-inside:auto}}"""

def dom(title,body,n=0):
    prefix="../" if n else ""
    nav='<nav><a href="'+prefix+'index.html">样稿总览</a>'+''.join(f'<a href="{prefix}round-{i:02d}/index.html">{TEXT[i][0]} R{i:02d}</a>' for i in TEXT)+'</nav>'
    return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+escape(title)+'</title><style>'+STYLE+'</style></head><body><main>'+nav+body+'</main></body></html>'

def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table></div>'

def pretty(x):
    return '<pre>'+escape(json.dumps(x,ensure_ascii=False,indent=2))+'</pre>'

def pct(v):
    return f"{v:.1f}%"

def sample(i,out,metric):
    folder=out/f"round-{i:02d}";body=read(folder/"prompt.json");audit=read(folder/"packet-audit.json");name,title,*paras=TEXT[i]
    lines=[f'<h1>{name} · {title}</h1>',f'<p class="muted">第 {i} 轮提案前的离线回放 · 英文任务指令：{escape(body["task"]["instruction"])}</p>',
           f'<p>{paras[0]}</p><p>{paras[1]}</p><p class="callout">{paras[2]}</p>',
           '<h2>这一轮的八个公开起点</h2><p>表中列出当前父策略。每个起点都从相同的初始摆放出发，与历史候选配对。S1 是认对对象，S2 是到达接触位置，S3 是实测提起或带动把手，S4 是具备放置条件或持续外拉，S5 是松手后再次确认。官方完成由模拟器单独判定。S0 表示尚未确认第一步。</p>']
    targets={"alphabet soup":"字母汤","tomato sauce":"番茄酱","black bowl":"黑碗","middle drawer handle":"中层把手"}
    tab=[]
    for r in body["public_starts"]:
        bad=r["first_blocker"];hold=r["still_holding"]
        tab.append([r["slot"],"成功" if r["official"] else "未完成"," / ".join(targets.get(k,k)+f' S{v}' for k,v in r["stages"].items()),r["macros_used"],
                    "已确认持物" if hold is True else "已确认清除" if hold is False else "未知",
                    (bad["op"]+" · "+str(bad["macros"])+" 个动作") if bad else "未记录失败回执"])
    lines.extend([table(["起点","官方结果","各对象实证阶段","动作总数","最后持物证据","首次失败工具"],tab),
                 '<h2>两条时间线与六张相机图</h2><p>固定相机看全景，腕部相机随机械臂移动。点图可以打开该张发给模型的 PNG。图下注明实际相机步数；同一图用于两个事件时，模型只接收一份图片。</p>'])
    for c in body["case_timelines"]:
        policy="当前父策略" if c["policy"]=="parent" else f'第 {int(c["policy"][1:3])} 轮历史候选'
        gallery=''
        for f in c["frames"]:
            cam="固定相机" if f["camera"]=="agentview" else "腕部相机"
            phrase=f'{cam} · 第 {f["step"]} 步'
            cap=phrase if f["step"]==f["event_step"] else phrase+f'（关联第 {f["event_step"]} 步）'
            gallery+=f'<figure><a href="{f["file"]}"><img loading="lazy" width="256" height="256" src="{f["file"]}" alt="{policy} {c["slot"]} {phrase}"></a><figcaption>{f["file"]} · {cap}</figcaption></figure>'
        lines.extend([f'<h3>{policy} · {c["slot"]} · 共 {c["commands"]} 个动作</h3>',f'<div class="gallery">{gallery}</div>',
                      '<details><summary>查看这条时间线给模型的逐步证据</summary>'+pretty(c["key_events"])+'</details>'])
    lines.extend(['<h2>核对模型原文</h2>',f'<p>V5 同轮正文有 {metric["v5_chars"]:,} 个字符，这份为 {metric["v6_chars"]:,} 个字符。下面的可读版仅展开缩进，英文内容保持原样。中文导读留在本页。</p>',
                  '<p><a href="prompt.json">打开完整紧凑正文（JSON）</a>　<a href="packet-audit.json">查看系统消息、图片标签与来源校验</a></p>',
                  '<details><summary>展开完整英文正文</summary>'+pretty(body)+'</details>',
                  '<details><summary>展开系统消息与六条图片标签</summary>'+pretty({"system":audit["system"],"image_labels":audit["image_labels"],"max_tokens":audit["max_tokens"]})+'</details>',
                  '<footer>实验处于离线样稿审阅阶段。图片与测量来自 V5 公开试次，这份 V6 请求尚未发送。</footer>'])
    write(folder/"index.html",dom(title,''.join(lines),i))

def build(out=OUTPUT):
    m=read(out/"v5_vs_v6_brief_metrics.json");rows=m["rounds"]
    for i in TEXT:
        sample(i,out,rows[i-1])
    x=median(r["v5_chars"] for r in rows);y=median(r["v6_chars"] for r in rows)
    full=[r["v6_chars_system_and_labels"] for r in rows]
    links=''.join(f'<a href="round-{i:02d}/index.html"><strong>{sp[0]} · R{i:02d}</strong><span>{sp[1]}</span></a>' for i,sp in TEXT.items())
    intro=f'<h1>{TITLE}</h1><p>先看<strong>双罐</strong>。同一个起点，两套策略都提起了罐头，也都没完成放置。两份回执却能分清一次还没测到篮底，另一次已经有 17 个单件落点。其余三份分别展示怎样读一次边缘抓取、一次耗费动作的放置失败，以及一次抽屉重试。</p><div class="cards">{links}</div>'
    body=intro+f'<h2>十轮重放，有哪些变化</h2><p>每轮仍保留八个公开起点和完整父策略源码。十轮正文长度的中位数从 <strong>{x:,.0f} 缩至 {y:,.0f} 个字符</strong>，约缩短 {pct(100*(1-y/x))}。图片从每轮 8 张变为 6 张，十轮共 60 张；每一轮内部均已核对像素唯一性，每个案例都有图片。</p><p>主表和原始正文均按 Unicode 字符计数。系统消息及六条图片标签另计，V6 所有文本合计范围为 {min(full):,} 至 {max(full):,} 字符，图片本身另附。没有向模型发送请求，无法提供 V6 实际计费 token 或任务成功率。</p>'
    labels={"spatial":"黑碗","long":"双罐","object":"单罐","goal":"抽屉"}
    body+=table(["轮次","任务","V5 正文字符","V6 正文字符","V5 第二案例图数","V6 第二案例图数"],[(f'R{r["round"]:02d}',labels[r["task"]],f'{r["v5_chars"]:,}',f'{r["v6_chars"]:,}',r["second_case_v5_images"],r["second_case_v6_images"]) for r in rows])
    body+='<h2>同一套工具，两个策略组</h2><p>固定 Agent 和 RSI 各轮有逐字一致的 17 项工具说明。模型现在能查到独立的抓取恢复仅用于黑碗、预留篮中空位指给下一件货物留位，以及观篮会移动机械臂、改变下一次看标签的角度。每轮能看当前父策略与自己的公开历史。未知、测得零和已拒收但从未执行的补丁各有独立含义。</p>'
    body+='<p>第 2 轮的老答复附带一个多余的 JSON 输出模式标记。新版移除这一个合规回显后，用真实冻结审查器接受了原来的 711 字符补丁。五种反例仍被拒收。七组放置 CPU 对照覆盖单件可放、二件可放、未测、零落点、只有单件落点及内部复看，逐组检查原来的返回值、几何搜索次数和动作指令。</p>'
    body+='<p><a href="v5_vs_v6_brief_metrics.json">十轮长度与选图指标</a>　<a href="v6_parser_checks.json">补丁验收与反例</a>　<a href="v6_cpu_checks.json">离线核验</a>　<a href="frozen-cpu.json">冻结底座 CPU 对照</a>　<a href="seed/prompt.json">固定 Agent 的初始请求正文</a></p>'
    body+='<footer>对照方法与历史数据来源见<a href="../2026-12-03-interface-audit/DeepSeek实际看到了什么.md">上一轮原始输入输出审计</a>。本次使用公开归档回放，没有启动仿真，也没有新增 DeepSeek 请求。四份样稿供正式实验前审阅。</footer>'
    write(out/"index.html",dom(TITLE,body))
if __name__=="__main__":
    build()
