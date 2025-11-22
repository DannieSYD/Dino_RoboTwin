#!/usr/bin/env python3
import argparse, sys, os, glob, time

def find_latest_result(task_name: str, policy_name: str, task_config: str, ckpt_setting: str):
    base = f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}"
    cand = sorted(glob.glob(os.path.join(base, '*', '_result.txt')))
    return cand[-1] if cand else None

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task_name', default='beat_block_hammer')
    p.add_argument('--policy_name', default='DP')
    p.add_argument('--task_config', default='demo_clean')
    p.add_argument('--ckpt_setting', default='aloha-agilex_clean_50')
    p.add_argument('--out', default=None, help='output markdown path (optional)')
    args = p.parse_args()

    latest = find_latest_result(args.task_name, args.policy_name, args.task_config, args.ckpt_setting)
    if latest is None:
        print('No evaluation result found. Expected under', f"eval_result/{args.task_name}/{args.policy_name}/{args.task_config}/{args.ckpt_setting}")
        sys.exit(1)

    with open(latest, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]
    # last numeric line is success rate (0..1), per eval_policy.py
    rate = None
    for l in reversed(lines):
        try:
            rate = float(l)
            break
        except Exception:
            continue
    if rate is None:
        print('Could not parse success rate from', latest)
        sys.exit(2)

    pct = round(rate*100, 2)
    ts = time.strftime('%Y%m%d_%H%M%S')
    out = args.out or f"reports/success_{args.policy_name}_{args.task_name}_{args.task_config}_{ts}.md"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as w:
        w.write(f"# Success Rate Report\n\n")
        w.write(f"- Task: {args.task_name}\n")
        w.write(f"- Policy: {args.policy_name}\n")
        w.write(f"- Task Config: {args.task_config}\n")
        w.write(f"- Ckpt Setting: {args.ckpt_setting}\n")
        w.write(f"- Result file: {latest}\n\n")
        w.write(f"## Success Rate\n")
        w.write(f"- success_rate: {rate:.4f} ({pct}%)\n")
    print(out)

if __name__ == '__main__':
    main()

