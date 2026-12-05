"""Collect Procgen CoinRun ("hard") with a uniform random policy over all 15 actions (Genie App. F.1).

Runs in a separate Python 3.10 venv (official procgen wheels stop at 3.10); the notebook sets it up.
Deterministic: same arguments -> byte-identical files, so the train set is regenerated each session.

Writes <out>/frames.npy  (N,64,64,3) uint8
       <out>/actions.npy (N,) int8; actions[i] = action taken at frame i, -1 = no valid transition i->i+1
       <out>/effect_mask.npy (N,) uint16, only with --effect-labels: bit b set if movement action b (0-8)
                              yields the same next frame as the action actually taken (L3 labels).
"""
import argparse, os
import numpy as np
from procgen import ProcgenGym3Env


def next_frame(env, state, a):
    env.set_state(state)
    env.act(np.array([a]))
    return env.observe()[1]['rgb'][0]


def effect_mask(env, a):
    s = env.get_state()
    ref = next_frame(env, s, a)
    m = sum(1 << b for b in range(9) if np.array_equal(next_frame(env, s, b), ref))
    env.set_state(s)
    return m


def check_determinism(seed=0):
    env = ProcgenGym3Env(num=1, env_name='coinrun', distribution_mode='hard', start_level=seed, num_levels=1)
    rng = np.random.default_rng(seed)
    for _ in range(30):
        s = env.get_state()
        a = int(rng.integers(15))
        assert np.array_equal(next_frame(env, s, a), next_frame(env, s, a)), 'procgen set_state is not deterministic'
        env.set_state(s)
        env.act(np.array([a]))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--levels', type=int, default=2000)
    p.add_argument('--steps', type=int, default=200, help='transitions per level (Genie used 1000)')
    p.add_argument('--effect-labels', action='store_true', help='record L3 effect masks (~10x slower)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    if args.effect_labels:
        check_determinism()
    os.makedirs(args.out, exist_ok=True)
    n = args.levels * (args.steps + 1)
    frames = np.lib.format.open_memmap(f'{args.out}/frames.npy', 'w+', np.uint8, (n, 64, 64, 3))
    actions = np.full(n, -1, np.int8)
    eq = np.zeros(n, np.uint16)
    rng = np.random.default_rng(args.seed)
    i = 0
    for lvl in range(args.start, args.start + args.levels):
        env = ProcgenGym3Env(num=1, env_name='coinrun', distribution_mode='hard',
                             start_level=lvl, num_levels=1, rand_seed=args.seed + lvl)
        for t in range(args.steps + 1):
            _, obs, first = env.observe()
            frames[i] = obs['rgb'][0]
            if t > 0 and first[0]:
                actions[i - 1] = -1  # previous step ended the episode; frame i is a reset frame
            if t < args.steps:
                a = int(rng.integers(15))
                if args.effect_labels:
                    eq[i] = effect_mask(env, a)
                env.act(np.array([a]))
                actions[i] = a
            i += 1
        if (lvl - args.start + 1) % 100 == 0:
            print(f'{lvl - args.start + 1}/{args.levels} levels')
    frames.flush()
    np.save(f'{args.out}/actions.npy', actions)
    if args.effect_labels:
        np.save(f'{args.out}/effect_mask.npy', eq)
    print(f'done: {n} frames, {(actions >= 0).sum()} valid transitions -> {args.out}')
