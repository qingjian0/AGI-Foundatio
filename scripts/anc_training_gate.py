"""Validate matched ANC optimizer-step evidence (not model capability)."""
import json
import math
import statistics
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(report):
    steps = report['steps']
    require(len(steps) == report['optimizer_steps'] >= 5, 'step count')
    n = report['batch_size'] * report['sequence_length']
    require(n > 0 and report['tokens_per_backend'] == len(steps)*n, 'token count')
    times = {k: [] for k in ('autograd', 'serial_adjoint')}
    limits = {'max_abs_logit_error': 1e-5, 'max_abs_clipped_gradient_error': 1e-7,
              'max_abs_parameter_error': 1e-6, 'abs_loss_difference_nats': 1e-5}
    for i, step in enumerate(steps, 1):
        require(step['optimizer_step'] == i, 'step index')
        require(step['warmup'] == (i == 1), 'warmup')
        require(sorted(step['execution_order']) == sorted(times), 'execution order')
        for key, limit in limits.items():
            require(0 <= step[key] <= limit, key)
        for key, samples in times.items():
            row = step['backends'][key]
            t = row['seconds']
            require(math.isfinite(t) and t > 0, 'duration')
            require(math.isfinite(row['loss_nats']), 'loss')
            require(math.isclose(row['byte_tokens_per_second'], n/t, rel_tol=1e-6), 'throughput')
            if i > 1:
                samples.append(t)
        a, s = (step['backends'][k]['loss_nats'] for k in times)
        require(math.isclose(abs(a-s), step['abs_loss_difference_nats'], abs_tol=1e-10), 'loss difference')
    speedup = statistics.median(times['autograd'])/statistics.median(times['serial_adjoint'])
    require(math.isclose(speedup, report['serial_adjoint_speedup_vs_autograd'], rel_tol=1e-6), 'speedup')
    return {'parity': 'pass', 'speedup': speedup, 'measured_steps': len(steps)-1, 'capability_verified': False}


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as f:
        print(json.dumps(validate(json.load(f))))
