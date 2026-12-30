"""Render the training units with the local MLX teacher, not the runtime."""

from pathlib import Path

from fast import BASE, load, original_voice, pack, speak, unpack

UNITS = (
    '早上好', '下午好', '晚上好', '欢迎回来', '请注意', '稍等一下',
    '今天的测试', '所有测试', '这次构建', '代码检查', '文件备份', '数据同步',
    '新的任务', '今天的会议', '下载任务', '系统更新', '语音服务', '本地模型',
    '已经全部通过了', '已经完成了', '已经开始了', '正在进行中', '已经取消了',
    '失败了', '还没有结束', '需要你确认', '已经准备好了', '出现了一个错误',
    '要听详细报告吗', '要再试一次吗', '需要我继续吗', '请稍后再试',
    '我会继续处理', '我已经把报告整理好了', '现在可以开始了', '辛苦了',
)
SOURCE = Path('runs/units')


def main():
    SOURCE.mkdir(parents=True, exist_ok=True)
    model = load(str(BASE))
    original = original_voice()
    q4 = unpack(pack(original))
    voice = q4 + 0.25 * (original - q4)
    for unit in UNITS:
        if (SOURCE / f'{unit}.wav').exists():
            continue
        end = '？' if unit.endswith('吗') else '。'
        speak(model, 'Chinese', unit + end, unit, vector=voice, seed=42, out=SOURCE)


if __name__ == '__main__':
    main()
