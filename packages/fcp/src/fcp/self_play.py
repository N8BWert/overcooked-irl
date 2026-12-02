"""
Methods for training an agent in self-play mode.

In the FCP paper, the author trains 32 self play agents, so this module is designed to
support training multiple agents in self-play mode.  This is fun because now we get to
train a ton of self-play agents here :).
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import NamedTuple

import flax.serialization
import jax
import jax.numpy as jnp
import optax
from cogrid.cogrid_env import CoGridEnv
from cogrid.envs import registry
from common.utilities import make_encode_orders_fn
from flax.training.train_state import TrainState
from layouts import register_layouts

from fcp.config import TrainingConfig
from fcp.history import HistoryEntry
from fcp.network import FCPActorCritic, FCPNetwork, ScannedLSTM

NUM_ACTIONS = 7
# The "no previous action" index for episode starts
NONE_ACTION = NUM_ACTIONS 


DEFAULTS = {
    "layout": "kitchen",
    "menu": "menu1",
    "time_limit": 300,
    "max_active": 3,
    "num_envs": 64,
    "rollout_len": 100,
    "updates": 200,
    "lr": 1e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_eps": 0.2,
    "vf_coef": 0.5,
    "ent_coef": 0.01,
    "max_grad_norm": 0.5,
    "epochs": 4,
    "minibatches": 4,
    "ckpt_every": 10,
    "seed": 0,
    "out_dir": "self_play_ckpts",
}

class Transition(NamedTuple):
    obs: jnp.ndarray
    orders: jnp.ndarray
    prev_a: jnp.ndarray
    prev_r: jnp.ndarray
    reset: jnp.ndarray
    action: jnp.ndarray
    logp: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray


# TODO: Complete this typing
@dataclass
class Runner:
    # The jax random number generator
    rng: jax.Array


def make_trainer(config: TrainingConfig, net: FCPNetwork, env: CoGridEnv):
    """
    Create a trainer for self-play training.

    Args:
        config: A dictionary containing the training configuration.
    Returns:
        A function that takes in a random key and returns the training state and update function.
    """
    v_reset, v_step = jax.vmap(env.jax_reset), jax.vmap(env.jax_step)
    E, T = config.num_envs, config.rollout_len
    B = 2 * E
    encode = make_encode_orders_fn(time_limit=config.time_limit)
    mb_size = B // config.minibatches

    def observe(obs_d, state):
        obs = jnp.stack([obs_d[0], obs_d[1]], axis=1).reshape(B, -1)
        orders = jax.vmap(encode)(state.extra_state["overcooked.order_recipe"], state.extra_state["overcooked.order_timer"])
        return obs, jnp.repeat(orders, 2, axis=0)

    def net_step(params, lstm, obs, orders, prev_a, prev_r, reset):
        lstm, logits, value = net.apply(
            params,
            lstm,
            obs[None],
            orders[None],
            prev_a[None],
            prev_r[None],
            reset[None]
        )
        return lstm, logits[0], value[0]

    def init(rng):
        k_net, k_env, rng = jax.random.split(rng, 3)
        obs_d, state, _ = v_reset(jax.random.split(k_env, E))
        obs, orders = observe(obs_d, state)
        lstm = ScannedLSTM.initial_carry(B)
        params = net.init(
            k_net,
            lstm,
            obs[None],
            orders[None],
            jnp.full((1, B), NONE_ACTION, jnp.int32),
            jnp.zeros((1, B)),
            jnp.ones((1, B), jnp.bool)
        )
        tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.lr, eps=1e-5)
        )
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
        runner = {
            "rng": rng,
            "state": state,
            "obs": obs,
            "orders": orders,
            "lstm": lstm,
            "prev_a": jnp.full((B,), NONE_ACTION, jnp.int32),
            "prev_r": jnp.zeros(B),
            "reset": jnp.ones(B, bool),
            "ep_ret": jnp.zeros(E)
        }
        return ts, runner

    def rollout(params, r):
        def step(c, _):
            rng, k_act, k_step, k_reset = jax.random.split(c["rng"], 4)
            lstm, logits, value = net_step(params, c["lstm"], c["obs"], c["orders"], c["prev_a"], c["prev_r"], c["reset"])
            action = jax.random.categorical(k_act, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(B), action]
            acts = action.reshape(E, 2)
            obs_d, state, rew_d, term_d, trunc_d, _ = v_step(
                jax.random.split(k_step, E),
                c["state"],
                {0: acts[:, 0], 1: acts[:, 1]}
            )
            reward = jnp.stack([rew_d[0], rew_d[1]], axis=1).reshape(B)
            done_e = term_d[0] | trunc_d[0]
            r_obs_d, r_state, _ = v_reset(jax.random.split(k_reset, E))
            sel = lambda new, old: jnp.where(done_e.reshape((E,) + (1,) * (old.ndim - 1)), new, old)
            state = jax.tree_util.tree_map(sel, r_state, state)
            obs_d = {a: sel(r_obs_d[a], obs_d[a]) for a in (0, 1)}
            obs, orders = observe(obs_d, state)
            done_b = jnp.repeat(done_e, 2)
            ep_ret = c["ep_ret"] + rew_d[0]
            fin = (jnp.where(done_e, ep_ret, 0.0).sum(), done_e.sum())
            tr = Transition(c["obs"], c["orders"], c["prev_a"], c["prev_r"], c["reset"], action, logp, value, reward, done_b)
            nc = {
                "rng": rng,
                "state": state,
                "obs": obs,
                "orders": orders,
                "lstm": lstm,
                "prev_a": jnp.where(done_b, NONE_ACTION, action),
                "prev_r": jnp.where(done_b, 0.0, reward),
                "reset": done_b,
                "ep_ret": jnp.where(done_e, 0.0, ep_ret)
            }
            return nc, (tr, fin)

        init_lstm = r["lstm"]
        r, (traj, fin) = jax.lax.scan(step, r, None, length=T)
        _, _, last_v = net_step(params, r["lstm"], r["obs"], r["orders"], r["prev_a"], r["prev_r"], r["reset"])
        return r, traj, init_lstm, last_v, (fin[0].sum(), fin[1].sum())

    def gae(traj, last_v):
        def f(c, x):
            adv, next_v = c
            rew, val, done = x
            delta = rew + config.gamma * next_v * (1 - done) - val
            adv = delta + config.gamma * config.gae_lambda * (1 - done) * adv
            return (adv, val), adv
        _, adv = jax.lax.scan(
            f,
            (jnp.zeros(B), last_v),
            (traj.reward, traj.value, traj.done.astype(jnp.float32)),
            reverse=True
        )
        return adv, adv + traj.value

    def loss_fn(params, lstm, mb, adv, target):
        _, logits, value = net.apply(params, lstm, mb.obs, mb.orders, mb.prev_a, mb.prev_r, mb.reset)
        logp_all = jax.nn.log_softmax(logits)
        logp = jnp.take_along_axis(logp_all, mb.action[..., None], -1)[..., 0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = jnp.exp(logp - mb.logp)
        pg = -jnp.minimum(
            ratio * adv,
            jnp.clip(
                ratio,
                1.0 - config.clip_eps,
                1.0 + config.clip_eps
            ) * adv
        ).mean()
        v_clip = mb.value + jnp.clip(value - mb.value, -config.clip_eps, config.clip_eps)
        vf = 0.5 * jnp.maximum((value - target) ** 2, (v_clip - target) ** 2).mean()
        ent = -(jnp.exp(logp_all) * logp_all).sum(-1).mean()
        return pg + config.vf_coef * vf - config.ent_coef * ent, (pg, vf, ent)

    @jax.jit
    def collect(params, r):
        """
        Perform a Rollout and GAE in jit 
        """
        r, traj, init_lstm, last_v, (fin_sum, fin_cnt) = rollout(params, r)
        adv, target = gae(traj, last_v)
        stats = {
            "ep_return_sum": fin_sum,
            "ep_count": fin_cnt,
            "mean_step_reward": traj.reward.mean()
        }
        return r, traj, init_lstm, adv, target, stats

    @jax.jit
    def minibatch_step(ts, init_lstm, traj, adv, target, idx):
        """
        One PPO gradient step on a subset of sequences. 
        """
        mb = jax.tree_util.tree_map(lambda x: x[:, idx], traj)
        lstm = jax.tree_util.tree_map(lambda x: x[idx], init_lstm)
        (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(
            ts.params, lstm, mb, adv[:, idx], target[:, idx]
        )
        return ts.apply_gradients(grads=g), {"loss": loss, "pg": aux[0], "vf": aux[1], "ent": aux[2]}

    def update(ts, r):
        r, traj, init_lstm, adv, target, stats = collect(ts.params, r)
        for _ in range(config.epochs):
            rng, k = jax.random.split(r["rng"])
            r["rng"] = rng
            perm = jax.random.permutation(k, B).reshape(config.minibatches, mb_size)
            for i in range(config.minibatches):
                ts, m = minibatch_step(ts, init_lstm, traj, adv, target, perm[i])
        return ts, r, {**stats, **m}

    return init, update

def save_params(params, path):
    with open(path, "wb") as f:
        f.write(flax.serialization.to_bytes(params))

def train(config: TrainingConfig):
    os.makedirs(config.out_dir, exist_ok=True)

    net = FCPActorCritic(num_actions=NUM_ACTIONS)
    register_layouts(
        config.layout,
        config.menu,
        max_orders_active=3,
        time_limit=300,
        tip_coefficient=0.0
    )
    env = registry.make(f"OvercookedV2-{config.layout}-{config.menu}", backend="jax")
    env.reset(seed=0)

    init, update = make_trainer(config, net, env)
    ts, r = init(jax.random.key(config.seed))
    history, window = [], [0.0, 0]
    p0 = os.path.join(config.out_dir, "ckpt_0000.msgpack")
    save_params(ts.params, p0)
    history.append(HistoryEntry(
        update=0,
        episode_return=float("nan"),
        path=p0
    ))
    t0 = time.time()
    for u in range(1, config.updates + 1):
        ts, r, s = update(ts, r)
        window[0] += float(s["ep_return_sum"])
        window[1] += int(s["ep_count"])
        if u % config.checkpoint_every == 0:
            ret = window[0] / window[1] if window[1] else float("nan")
            window = [0.0, 0]
            p = os.path.join(config.out_dir, f"ckpt_{u:04d}.msgpack")
            save_params(ts.params, p)
            history.append(HistoryEntry(
                update=u,
                episode_return=ret,
                path=p
            ))
            sps = u * config.rollout_len * config.num_envs / (time.time() - t0)
            print(f"update {u:5d} ep_return {ret:8.2f} ent {float(s['ent']):.3f} vf {float(s['vf']):.3f} {sps:,.0f} env-steps/s", flush=True)
    with open(os.path.join(config.out_dir, "history.json"), "w") as f:
        json.dump([e.to_dict() for e in history], f, indent=1)
    return ts, history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", type=str, default="kitchen")
    parser.add_argument("--menu", type=str, default="menu1")
    parser.add_argument("--time-limit", type=int, default=300)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout-len", type=int, default=100)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--vf-coefficient", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="self_play_ckpts")
    args = parser.parse_args()
    train(TrainingConfig(
        layout=args.layout,
        menu=args.menu,
        time_limit=args.time_limit,
        num_envs=args.num_envs,
        rollout_len=args.rollout_len,
        updates=args.updates,
        lr=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_epsilon,
        vf_coef=args.vf_coefficient,
        ent_coef=args.entropy_coefficient,
        max_grad_norm=args.max_grad_norm,
        epochs=args.epochs,
        minibatches=args.minibatches,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
        out_dir=args.out_dir
    ))

if __name__ == "__main__":
    main()
