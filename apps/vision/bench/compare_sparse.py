"""Replay identical DVS selections through each VLM. Write numeric per-frame evidence."""
import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import mean

ARMS = ('full_native', 'sparse_native', 'full320', 'sparse320')


def normalize(answer):
    return answer.strip().strip(' .!?').casefold()


def summarize(rows, arms, labels=None):
    summary = {'frames': len(rows), 'patch_frames': sum(row['roi'] is not None for row in rows)}
    for arm in arms:
        summary[arm] = {key: round(mean(row[arm][key] for row in rows), 2)
                        for key in ('ttft_ms', 'total_ms', 'prompt_tokens', 'output_tokens')}
        if labels:
            labelled = [row for row in rows if row['image'] in labels]
            hits = sum(normalize(row[arm]['description']) == normalize(labels[row['image']])
                       for row in labelled)
            summary[arm]['exact_match'] = [hits, len(labelled)]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--matched-density', action='store_true',
                        help='Compare full320, within-crop scaling and full-frame pixel scale')
    parser.add_argument('--selector', choices=['adaptive','continuous','directional','grid'], default='adaptive')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--question', help='Also score exact answers against manifest field "expected"')
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    labels = {s['image']:s['expected'] for s in samples if 'image' in s and 'expected' in s}
    if args.question and not labels:
        parser.error('--question needs labelled images in the manifest')
    args.output.mkdir(parents=True, exist_ok=True)
    arms = ('full320','sparse320','matched320') if args.matched_density else ARMS
    experiment = '--density-ablation' if args.matched_density else '--sparse'
    for model in args.models:
        if not re.fullmatch(r'[A-Za-z0-9._-]+', model):
            parser.error('Model IDs must use letters, numbers, periods, hyphens or underscores')
        for test in (['fixed8','quality'] if args.question else ['fixed8']):
            command = [str(args.replay.resolve()), str(args.manifest), '--model', model, experiment, args.selector]
            if test == 'quality':
                command.extend(['--prompt', args.question])
            output = subprocess.check_output(command, text=True)
            rows = [json.loads(line) for line in output.splitlines()]
            if not rows or any(row[arm]['model'] != model for row in rows for arm in arms):
                raise RuntimeError(f'Unexpected model in {model} replay')
            totals = summarize(rows, arms, labels if test == 'quality' else None)
            patch_rows = [row for row in rows if row['roi'] is not None]
            result = {'model': model, 'selector': args.selector, 'test': test, 'all': totals,
                      'patch_only': summarize(patch_rows, arms, labels if test == 'quality' else None)
                                    if patch_rows else None, 'frames': rows}
            suffix = '-density' if args.matched_density else ''
            target = args.output / f'{model}-{test}{suffix}.json'
            temporary = target.with_suffix('.tmp')
            temporary.write_text(json.dumps(result, ensure_ascii=False) + '\n', encoding='utf-8')
            temporary.replace(target)
            print(model, test, json.dumps(totals), flush=True)


if __name__ == '__main__':
    main()
