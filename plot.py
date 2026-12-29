import csv
import os
from typing import (
    Dict,
    List,
    Sequence,
    Tuple
)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import (
    AutoMinorLocator,
    MultipleLocator
)

from engine import Engines

RESULTS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
PLOTS_FOLDER = os.path.join(RESULTS_FOLDER, 'plots')

TABLE_FALSE_POSITIVE_RATES = (0.01, 0.05)

Results = Dict[Engines, Tuple[List[float], List[float]]]


def load_results(engine: Engines) -> Tuple[List[float], List[float]]:
    true_positive_rates = [1.0]
    false_positive_rates = [1.0]

    with open(os.path.join(RESULTS_FOLDER, '%s.csv' % engine.value), 'r', newline='') as f:
        for row in csv.DictReader(f):
            true_positive_rates.append(float(row['true_positive_rate']))
            false_positive_rates.append(float(row['false_positive_rate']))

    true_positive_rates.append(0.0)
    false_positive_rates.append(0.0)

    return true_positive_rates, false_positive_rates


def plot_roc(
        results: Results,
        path: str,
        xlim: Tuple[float, float],
        ylim: Tuple[float, float],
        xtick: float,
        ytick: float) -> None:
    fig, ax = plt.subplots()

    for engine, (true_positive_rates, false_positive_rates) in results.items():
        ax.plot(false_positive_rates, true_positive_rates, label=engine.value)
    ax.plot([0, 1], [0, 1], ls='--', c='.3')

    ax.legend(loc='lower right')
    ax.set_title('ROC for VAD Engines')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    ax.xaxis.set_major_locator(MultipleLocator(xtick))
    ax.yaxis.set_major_locator(MultipleLocator(ytick))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(which='major', color='#CCCCCC', linestyle='--')
    ax.grid(which='minor', color='#CCCCCC', linestyle=':')

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

    print('saved plot to `%s`' % path)


def true_positive_rate_at(
        true_positive_rates: Sequence[float],
        false_positive_rates: Sequence[float],
        target: float) -> float:
    best: Dict[float, float] = dict()
    for tpr, fpr in zip(true_positive_rates, false_positive_rates):
        best[fpr] = max(tpr, best.get(fpr, 0.0))

    x = sorted(best.keys())
    return float(np.interp(target, x, [best[fpr] for fpr in x]))


def print_table(results: Results) -> None:
    print('\n| Engine | %s |' % ' | '.join('TPR at %g%% FPR' % (x * 100) for x in TABLE_FALSE_POSITIVE_RATES))
    print('|:---:|%s' % (':---:|' * len(TABLE_FALSE_POSITIVE_RATES)))
    for engine, (true_positive_rates, false_positive_rates) in results.items():
        values = [
            true_positive_rate_at(true_positive_rates, false_positive_rates, x) for x in TABLE_FALSE_POSITIVE_RATES]
        print('| %s | %s |' % (engine.value, ' | '.join('%.1f%%' % (x * 100) for x in values)))


def main() -> None:
    os.makedirs(PLOTS_FOLDER, exist_ok=True)

    results = dict((engine, load_results(engine)) for engine in Engines)

    plot_roc(
        results,
        path=os.path.join(PLOTS_FOLDER, 'roc.png'),
        xlim=(0, 1),
        ylim=(0, 1),
        xtick=0.1,
        ytick=0.1)
    plot_roc(
        results,
        path=os.path.join(PLOTS_FOLDER, 'roc_zoomed.png'),
        xlim=(0, 0.05),
        ylim=(0.5, 1),
        xtick=0.01,
        ytick=0.1)

    print_table(results)


if __name__ == '__main__':
    main()
