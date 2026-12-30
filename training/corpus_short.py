"""Choose short sentences with varied openings. Long sentences rarely start with sounds like "c" or "ch".

.venv/bin/python training/corpus_short.py    -> runs/corpus-short/texts.tsv

Ids: s Mandarin, a Mandarin status phrases, q English. Never train on t, v and u: they are the test set.
Sentences come from Tatoeba (CC BY 2.0 FR). The status phrases are made here.
"""

import bz2
import random
import re
from collections import Counter
from pathlib import Path

from pypinyin import lazy_pinyin

from corpus_en import DATA, SKIP, load_dict

OUT = Path('runs/corpus-short')
UNSAFE = re.compile('[死杀尸奸妓毒枪血裸]|汤姆|玛丽|自杀|强暴')
NOUNS = '''编译 部署 测试 草稿 插件 查询 程序 窗口 磁盘 存储 代码 登录 地址 电量 订单 端口 发布 分支 服务 格式 更新 功能 构建 工具 规则
函数 合并 环境 缓存 会话 计划 接口 进程 镜像 开关 空间 快照 快递 链接 列表 密码 命令 目录 内存 配置 排序 批量任务 屏幕 签名 权限 确认信
任务 日历 日志 软件 扫描 设置 时间 数据 搜索 索引 提交 题目 天气 通知 同步 图片 推送 网络 文档 系统 下载 消息 校验 压缩包 验证码 应用
邮件 域名 音量 运行环境 摘要 证书 主机 桌面 资料 字体 自动备份 总结 组件 作业 草图 参数 层级 差异 超时时间 出口 传输 词典 错误报告'''.split()
STATES = '''已经准备好了 已经完成 失败了 有变化 不见了 还没开始 正常 需要检查 出了点问题 快好了 太多了 不对 可以用了 要重新来 已经关闭
找不到 改好了 没有响应 都在这里 暂时停用'''.split()
TESTS = '''代码改了三行。 测试完成了。 大家都在等你。 错误已经修好了。 到时间了。 菜已经做好了。 地址不正确。 从今天开始。 打开文件。 草稿写完了。
等一下再说。 东西找到了。 贝壳很漂亮。 班车来了。 共有三个。 告诉他吧。 他们到了。 太晚了。 特别好。 跑完了。 看完了。 开始吧。 报告写好了。
备份失败了。 部署成功了。 服务器重启了。 登录失败了。 当前没有任务。 提交已经合并。 通知已经发送。 更新完成了。 构建失败了。 工作结束了。
检查通过了。 警告有两个。 权限不够。 请稍等。 这个文件很大。 正在下载。 查询结果为空。 程序出错了。 数据已经保存。 日志太长了。
自动保存完成。 磁盘快满了。 可以开始了。 配置有问题。 不用担心。'''.split()


def spread_openings(pool, opening, count):
    """Pick sentences so that every opening sound gets its turn. Rare ones run out first."""
    seen, chosen = Counter(), []
    pool = {t: opening(t) for t in pool}
    for _ in range(count):
        best = min(pool, key=lambda t: (seen[pool[t]], seen[pool[t][:1]]))
        key = pool.pop(best)
        seen[key] += 1
        seen[key[:1]] += 1
        chosen.append(best)
    return chosen


def main():
    rng, used = random.Random(42), set(TESTS)
    for folder in ('corpus2', 'corpus-en'):
        used |= {line.split('\t')[1] for line in Path(f'runs/{folder}/texts.tsv').read_text().splitlines()}
    chinese = set()
    for line in Path('runs/corpus/tatoeba.tsv').read_text(encoding='utf8').splitlines():
        text = line.split('\t')[2]
        if re.fullmatch(r'[\u4e00-\u9fff]{3,7}[。！？]', text) and not UNSAFE.search(text) and text not in used:
            try:
                text.encode('gb2312')  # Drop traditional characters.
            except UnicodeEncodeError:
                continue
            chinese.add(text)
    words, english = load_dict(), {}
    with bz2.open(DATA / 'eng_sentences.tsv.bz2', 'rt', encoding='utf8') as f:
        for line in f:
            text = line.rstrip('\n').split('\t')[2]
            tokens = re.findall(r"[a-z']+", text.lower())
            if (re.fullmatch(r"[A-Z][a-z' ]+[.?!]", text) and not SKIP.search(text) and 2 <= len(tokens) <= 4
                    and text not in used and all(t in words for t in tokens)):
                english[text] = tuple(re.sub(r'\d', '', p) for p in words[tokens[0]][:2])

    def syllable(text):
        whole = lazy_pinyin(text[0])[0]
        initial = re.match('[zcs]h|[bpmfdtnlgkhjqxrzcsyw]?', whole)[0]
        return initial, whole

    zh = spread_openings(rng.sample(sorted(chinese), len(chinese)), syllable, 540)
    en = spread_openings(rng.sample(sorted(english), len(english)), english.get, 440)
    status = {f'{noun}{state}。' for noun in NOUNS for state in STATES} - used
    status = spread_openings(rng.sample(sorted(status), len(status)), syllable, 260)
    zh_test, en_test = set(rng.sample(zh, 40)), set(rng.sample(en, 40))
    rows = [(f't{i:04}', t) for i, t in enumerate(TESTS)]
    for letter, texts in (('v', sorted(zh_test)), ('u', sorted(en_test)), ('s', [t for t in zh if t not in zh_test]),
                          ('a', status), ('q', [t for t in en if t not in en_test])):
        rows += [(f'{letter}{i:04}', t) for i, t in enumerate(texts)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'texts.tsv').write_text(''.join(f'{n}\t{t}\n' for n, t in rows), encoding='utf8')
    starts = Counter(syllable(t)[0] for n, t in rows if n[0] in 'sa')
    print(len(rows), Counter(n[0] for n, _ in rows), dict(starts.most_common()))


if __name__ == '__main__':
    main()
