#!/usr/bin/env python3
"""Redraw VitaminC v2 test results from saved aggregates; never call model APIs."""
import argparse
import csv
import json
from pathlib import Path

import run_final_eval as final

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'code/final_eval_results_v2')
    args = parser.parse_args()
    metadata = json.loads((args.out / 'report_metadata.json').read_text())
    if metadata['version'] != 'v2' or metadata['stage'] != 'test' or not metadata['complete']:
        raise ValueError('Expected a completed VitaminC v2 test report')
    with (args.out / 'summary.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key not in ('method', 'jev_model', 'llm_model'):
                row[key] = json.loads(value) if value else None
        if row['samples'] != metadata['sample_count']:
            raise ValueError('Summary and metadata sample counts differ')
    final.plot_reports(args.out, rows, metadata['llm_rates_usd_per_million_tokens'])
    print('Redrew VitaminC v2 figure and cost plot data from saved aggregates; no API calls.')


if __name__ == '__main__':
    main()
