"""Plan simultaneous mean-difference precision from the GT-234 pilot."""
import csv
from pathlib import Path
from statistics import stdev
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]


def plan():
    with (ROOT / 'development/gt234/paired.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    seeds = range(45907, 45923, 2)
    modes = ('adaptive', 'refined')
    index = {(int(r['seed']), r['mode'], r['latency']): r for r in rows}
    if len(index) != 32 or len(rows) != 32:
        raise ValueError('incomplete or duplicated pilot')
    for mode in modes:
        for metric, target in [('ens', 10), ('lole', 3)]:
            means = [sum(float(index[s, mode, l][metric]) for l in ('sampled', 'stress')) / 2
                     for s in seeds]
            sd = stdev(means)
            for factor in (1, 1.25, 1.5):
                for n in range(2, 10001):
                    width = t.ppf(1 - .05 / 8, n - 1) * sd * factor / n**.5
                    if width <= target:
                        yield mode, metric, round(sd, 4), factor, n
                        break
                else:
                    raise ValueError('design exceeds search limit')


if __name__ == '__main__':
    for row in plan():
        print(*row)
