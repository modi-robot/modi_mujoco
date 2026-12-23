"""只读显示训练进度、固定验证与留出测试，训练中可独立运行。"""
from pathlib import Path
import argparse
import json
import time


def rows(file):
    if not file.exists():
        return []
    return [json.loads(s) for s in file.read_text().splitlines() if s.endswith('}')]


def status(root):
    for task in ('sorter','drawer','balance'):
        path = root/task
        current = path/'status.json'
        if not current.exists():
            print(task, '等待策略')
            continue
        s = json.loads(current.read_text())
        metrics = rows(path/'metrics.jsonl')[-60:]
        val = rows(path/'eval/results.jsonl')
        recent = rows(path/'episodes.jsonl')[-50:]
        print(task, s['updates'], '/', s['limit'], '更新，', s['steps'], '在线步，',
              s['human_steps'], '纠偏步，最近探索成功',
              sum(e['success'] for e in recent), '/', len(recent))
        if len(metrics) >= 2:
            a,b = metrics[0],metrics[-1]
            rate = (b['updates']-a['updates']) / (b['stamp']-a['stamp'])
            left = max(0, s['limit'] - s['updates'])
            print('    速度 %.1f 次/秒，剩余更新约 %.1f 分钟，不含评测' % (rate,left/rate/60))
        if not (path/'finished.json').exists() and time.time()-s['stamp']>60:
            print('    超过一分钟没有更新，检查 STOP、logs 和运行进程')
        if val:
            print('    预训练', val[0]['success'], '/ 32，最近验证',
                  [(r['updates'], r['success']) for r in val[1:][-4:]])
        final = path/'final/comparison.json'
        if final.exists():
            results = json.loads(final.read_text())
            print('    留出测试', {name:(r['updates'],r['success'],r['total']) for name,r in results.items()})
        elif (path/'finished.json').exists():
            print('    优化结束，等待评估', len(val)-1, '/ 80')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    status(parser.parse_args().root)
