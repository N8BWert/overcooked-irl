"""
Methods for training an agent in self-play mode.

In the FCP paper, the author trains 32 self play agents, so this module is designed to
support training multiple agents in self-play mode.  This is fun because now we get to
train a ton of self-play agents here :).
"""

import argparse
import json
import math
import os
import time
from typing import NamedTuple

import flax.serialization
import jax
import jax.numpy as jnp
import optax
from cogrid.cogrid_env import CoGridEnv
from cogrid.envs import registry
from cogrid.envs.overcooked import v2_objects
from common import ORDER_TIME_LIMIT
from common.curriculum.no_deadline import (
    register_no_deadline_layout,
    register_no_deadline_layout_with_menu,
)
from common.features.object_distances_feature import ObjectType
from common.layout import register_layout
from common.utilities import make_encode_orders_fn
from flax.training.train_state import TrainState

from fcp.config import TrainingConfig
from fcp.history import HistoryEntry
from fcp.network import FCPActorCritic, FCPNetwork, ScannedLSTM

NUM_ACTIONS = 7
# The "no previous action" index for episode starts
NONE_ACTION = NUM_ACTIONS 


class Transition(NamedTuple):
    obs: jnp.ndarray
    object_distances: jnp.ndarray
    orders: jnp.ndarray
    prev_a: jnp.ndarray
    prev_r: jnp.ndarray
    reset: jnp.ndarray
    action: jnp.ndarray
    logp: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray


def _count_completed_recipes(
    previous_orders: jnp.ndarray,
    current_orders: jnp.ndarray,
    previous_timers: jnp.ndarray,
    recipe_names: tuple[str, ...],
) -> dict[str, jnp.ndarray]:
    # Expired orders also disappear, but their timer is at most one before the tick.
    completed_slots = (
        (previous_orders >= 0)
        & (current_orders == -1)
        & (previous_timers > 1)
    )
    return {
        name: jnp.sum(completed_slots & (previous_orders == recipe_idx)).astype(jnp.int32)
        for recipe_idx, name in enumerate(recipe_names)
    }


def make_trainer(
    config: TrainingConfig,
    net: FCPNetwork,
    env: CoGridEnv,
    time_limit: int,
    previous_trainstate: TrainState | None = None,
    previous_runner: dict | None = None,
):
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
    encode = make_encode_orders_fn(time_limit=time_limit)
    mb_size = B // config.minibatches
    object_distances_dim = len(ObjectType)
    recipe_names = tuple(recipe.result for recipe in v2_objects.OPEN_POT_RECIPES)

    def zero_recipe_counts():
        return {name: jnp.int32(0) for name in recipe_names}

    def observe(obs_d, state):
        observations = jnp.stack([obs_d[0], obs_d[1]], axis=1).reshape(B, -1)
        obs = observations[:, :-object_distances_dim]
        object_distances = observations[:, -object_distances_dim:]
        orders = jax.vmap(encode)(state.extra_state["overcooked.order_recipe"], state.extra_state["overcooked.order_timer"])
        return obs, object_distances, jnp.repeat(orders, 2, axis=0)

    def net_step(params, lstm, obs, object_distances, orders, prev_a, prev_r, reset):
        lstm, logits, value = net.apply(
            params,
            lstm,
            obs[None],
            object_distances[None],
            orders[None],
            prev_a[None],
            prev_r[None],
            reset[None]
        )
        return lstm, logits[0], value[0]

    def init(rng):
        if previous_trainstate is None and previous_runner is None:
            k_net, k_env, rng = jax.random.split(rng, 3)
            obs_d, state, _ = v_reset(jax.random.split(k_env, E))
            obs, object_distances, orders = observe(obs_d, state)
            lstm = ScannedLSTM.initial_carry(B)
            params = net.init(
                k_net,
                lstm,
                obs[None],
                object_distances[None],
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
                "object_distances": object_distances,
                "orders": orders,
                "lstm": lstm,
                "prev_a": jnp.full((B,), NONE_ACTION, jnp.int32),
                "prev_r": jnp.zeros(B),
                "reset": jnp.ones(B, bool),
                "ep_ret": jnp.zeros(E),
                "recipes_completed": zero_recipe_counts(),
            }
        else:
            k_net, k_env, rng = jax.random.split(rng, 3)
            obs_d, state, _ = v_reset(jax.random.split(k_env, E))
            obs, object_distances, orders = observe(obs_d, state)
            ts = previous_trainstate
            runner = previous_runner
            runner["state"] = state
            runner["obs"] = obs
            runner["object_distances"] = object_distances
            runner["orders"] = orders
            runner["recipes_completed"] = zero_recipe_counts()
        return ts, runner

    def rollout(params, r):
        r = {**r, "recipes_completed": zero_recipe_counts()}

        def step(c, _):
            rng, k_act, k_step, k_reset = jax.random.split(c["rng"], 4)
            lstm, logits, value = net_step(params, c["lstm"], c["obs"], c["object_distances"], c["orders"], c["prev_a"], c["prev_r"], c["reset"])
            action = jax.random.categorical(k_act, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(B), action]
            acts = action.reshape(E, 2)
            obs_d, step_state, rew_d, term_d, trunc_d, _ = v_step(
                jax.random.split(k_step, E),
                c["state"],
                {0: acts[:, 0], 1: acts[:, 1]}
            )
            previous_orders = c["state"].extra_state["overcooked.order_recipe"]
            previous_timers = c["state"].extra_state["overcooked.order_timer"]
            current_orders = step_state.extra_state["overcooked.order_recipe"]
            completed_counts = _count_completed_recipes(
                previous_orders,
                current_orders,
                previous_timers,
                recipe_names,
            )
            reward = jnp.stack([rew_d[0], rew_d[1]], axis=1).reshape(B)
            done_e = term_d[0] | trunc_d[0]
            r_obs_d, r_state, _ = v_reset(jax.random.split(k_reset, E))
            sel = lambda new, old: jnp.where(done_e.reshape((E,) + (1,) * (old.ndim - 1)), new, old)
            state = jax.tree_util.tree_map(sel, r_state, step_state)
            obs_d = {a: sel(r_obs_d[a], obs_d[a]) for a in (0, 1)}
            obs, object_distances, orders = observe(obs_d, state)
            done_b = jnp.repeat(done_e, 2)
            ep_ret = c["ep_ret"] + rew_d[0]
            fin = (jnp.where(done_e, ep_ret, 0.0).sum(), done_e.sum())
            tr = Transition(c["obs"], c["object_distances"], c["orders"], c["prev_a"], c["prev_r"], c["reset"], action, logp, value, reward, done_b)
            nc = {
                "rng": rng,
                "state": state,
                "obs": obs,
                "object_distances": object_distances,
                "orders": orders,
                "lstm": lstm,
                "prev_a": jnp.where(done_b, NONE_ACTION, action),
                "prev_r": jnp.where(done_b, 0.0, reward),
                "reset": done_b,
                "ep_ret": jnp.where(done_e, 0.0, ep_ret),
                "recipes_completed": {
                    name: c["recipes_completed"][name] + completed_counts[name]
                    for name in recipe_names
                },
            }
            return nc, (tr, fin)

        init_lstm = r["lstm"]
        r, (traj, fin) = jax.lax.scan(step, r, None, length=T)
        _, _, last_v = net_step(params, r["lstm"], r["obs"], r["object_distances"], r["orders"], r["prev_a"], r["prev_r"], r["reset"])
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
        _, logits, value = net.apply(
            params,
            lstm,
            mb.obs,
            mb.object_distances,
            mb.orders,
            mb.prev_a,
            mb.prev_r,
            mb.reset,
        )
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
            "mean_step_reward": traj.reward.mean(),
            "recipes_completed": r["recipes_completed"],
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

    # Beginning the Curriculum Training
    net = FCPActorCritic(num_actions=NUM_ACTIONS)
    update = 0

    # Stage 1: Learning to cook
    #
    # The first stage of training is to learn how the cooking mechanics work.  In this
    # stage, we're going to use the super simple "simple_kitchen" layout and the 
    # "onion_soup_menu" menu.  We'll train this agent until it can reliably cook
    # and deliver onion soup.  This should (ideally) ensure that the agent has learned
    # the basic mechanics of cooking and can reliably cook and deliver onion soup.
    print("", flush=True)
    print("---- Stage 1: Learning to cook ----", flush=True)
    print("", flush=True)

    stage_1_reward = -1.0
    stage_1_name = register_no_deadline_layout("simple_kitchen", "onion_soup_menu")
    stage_1_env = registry.make(stage_1_name, backend="jax")
    stage_1_env.reset(seed=0)

    # Create trainer and save initial parameters
    stage_1_init, stage_1_update = make_trainer(config, net, stage_1_env, 100000)
    stage_ts, stage_r = stage_1_init(jax.random.key(config.seed))
    stage_1_window = [0.0, 0]
    os.makedirs(os.path.join(config.out_dir, "stage_1"), exist_ok=True)
    stage_1_path = os.path.join(config.out_dir, "stage_1", "ckpt_0000.msgpack")
    save_params(stage_ts.params, stage_1_path)
    stage_1_updates = 0
    onion_soup_cleaned = 0
    # while onion_soup_cleaned < config.num_envs / 2:
    #     if stage_1_updates > config.stage_1_max_updates:
    #         raise RuntimeError(f"Stage 1 failed to reach threshold {config.stage_1_threshold} after {config.stage_1_max_updates} updates.")
    #     stage_ts, stage_r, s = stage_1_update(stage_ts, stage_r)
    #     stage_1_window[0] += float(s["ep_return_sum"])
    #     stage_1_window[1] += int(s["ep_count"])
    #     ret = stage_1_window[0] / stage_1_window[1] if stage_1_window[1] else float("nan")
    #     if update % config.checkpoint_every == 0:
    #         ret = stage_1_window[0] / stage_1_window[1] if stage_1_window[1] else float("nan")
    #         stage_1_window = [0.0, 0]
    #         p = os.path.join(config.out_dir, "stage_1", f"ckpt_{update:04d}.msgpack")
    #         save_params(stage_ts.params, p)
    #         print(f"Stage 1 update {update:5d} ep_return {ret:8.2f} ent {float(s['ent']):.3f} vf {float(s['vf']):.3f}", flush=True)
    #         print(f"Stage 1 recipes completed: {s['recipes_completed']['onion_soup']}", flush=True)
    #         onion_soup_cleaned = s['recipes_completed']['onion_soup']
    #     update += 1
    #     stage_1_updates += 1

    # Save the final parameters from stage 1
    stage_1_final_path = os.path.join(config.out_dir, "stage_1", "ckpt_final.msgpack")
    save_params(stage_ts.params, stage_1_final_path)
    print("", flush=True)
    print("---- Stage 1: Complete ----", flush=True)
    print("", flush=True)

    # Stage 2: Learning more recipes
    #
    # The second stage of training is to learn how to cook more recipes.  In this stage,
    # we're going to still use the "simple_kitchen" layout, but we're going to use the
    # more complex "menu1" menu.  This menu has all of the recipes in the game, so this
    # stage will ensure that the agent can cook all of the recipes in the game.
    print("", flush=True)
    print("---- Stage 2: Learning more recipes ----", flush=True)
    print("", flush=True)

    target_recipes = [
        ["onion_soup"],
        ["soup_onion_onion_tomato", "soup_mushroom_onion_onion", "soup_broccoli_onion_onion"],
        ["soup_broccoli_broccoli_onion", "soup_onion_tomato_tomato", "soup_mushroom_mushroom_onion"],
        ["soup_broccoli_onion_tomato", "soup_broccoli_mushroom_onion", "soup_broccoli_mushroom_tomato", "soup_mushroom_onion_tomato"],
        ["soup_broccoli_broccoli_mushroom", "soup_broccoli_mushroom_mushroom", "soup_broccoli_broccoli_tomato", "soup_broccoli_tomato_tomato", "soup_mushroom_mushroom_tomato", "soup_mushroom_tomato_tomato"],
        ["tomato_soup", "soup_broccoli_broccoli_broccoli", "soup_mushroom_mushroom_mushroom"]
    ]
    recipe_group_menus = [
        {
            # Onion Soup
            "onion_soup": 1.0,
        },
        {
            # All Onions + 1 other ingredient
            "soup_onion_onion_tomato": 0.3,
            "soup_mushroom_onion_onion": 0.3,
            "soup_broccoli_onion_onion": 0.3,

            # Onion Soup
            "onion_soup": 0.1
        },
        {
            # 1 Onion + 2 Same Others
            "soup_broccoli_broccoli_onion": 0.25,
            "soup_onion_tomato_tomato": 0.25,
            "soup_mushroom_mushroom_onion": 0.25,

            # All Onions + 1 other ingredient
            "soup_onion_onion_tomato": 0.05,
            "soup_mushroom_onion_onion": 0.05,
            "soup_broccoli_onion_onion": 0.05,

            # Onion Soup
            "onion_soup": 0.05
        },
        {
            # Combinations of all ingredients
            "soup_broccoli_onion_tomato": 0.2,
            "soup_broccoli_mushroom_onion": 0.2,
            "soup_broccoli_mushroom_tomato": 0.2,
            "soup_mushroom_onion_tomato": 0.2,

            # 1 Onion + 2 same others
            "soup_broccoli_broccoli_onion": 0.03,
            "soup_onion_tomato_tomato": 0.03,
            "soup_mushroom_mushroom_onion": 0.03,

            # All onions + 1 other ingredient
            "soup_onion_onion_tomato": 0.03,
            "soup_mushroom_onion_onion": 0.03,
            "soup_broccoli_onion_onion": 0.03,

            # onion soup
            "onion_soup": 0.02
        },
        {
            # Two non-onions + 1 other non-onion
            "soup_broccoli_broccoli_mushroom": 0.12,
            "soup_broccoli_mushroom_mushroom": 0.12,
            "soup_broccoli_broccoli_tomato": 0.12,
            "soup_broccoli_tomato_tomato": 0.12,
            "soup_mushroom_mushroom_tomato": 0.12,
            "soup_mushroom_tomato_tomato": 0.12,

            # Combinations of all ingredients
            "soup_broccoli_onion_tomato": 0.026,
            "soup_broccoli_mushroom_onion": 0.026,
            "soup_broccoli_mushroom_tomato": 0.026,
            "soup_mushroom_onion_tomato": 0.026,

            # 1 Onion + 2 same others
            "soup_broccoli_broccoli_onion": 0.025,
            "soup_onion_tomato_tomato": 0.025,
            "soup_mushroom_mushroom_onion": 0.025,

            # All onions + 1 other ingredient
            "soup_onion_onion_tomato": 0.025,
            "soup_mushroom_onion_onion": 0.025,
            "soup_broccoli_onion_onion": 0.025,

            # onion soup
            "onion_soup": 0.026
        },
        {
            # All the same ingredient
            "tomato_soup": 0.25,
            "soup_broccoli_broccoli_broccoli": 0.25,
            "soup_mushroom_mushroom_mushroom": 0.25,

            # Two non-onions + 1 other non-onion
            "soup_broccoli_broccoli_mushroom": 0.015,
            "soup_broccoli_mushroom_mushroom": 0.015,
            "soup_broccoli_broccoli_tomato": 0.015,
            "soup_broccoli_tomato_tomato": 0.015,
            "soup_mushroom_mushroom_tomato": 0.015,
            "soup_mushroom_tomato_tomato": 0.015,

            # Combinations of all ingredients
            "soup_broccoli_onion_tomato": 0.015,
            "soup_broccoli_mushroom_onion": 0.015,
            "soup_broccoli_mushroom_tomato": 0.015,
            "soup_mushroom_onion_tomato": 0.015,

            # 1 Onion + 2 same others
            "soup_broccoli_broccoli_onion": 0.015,
            "soup_onion_tomato_tomato": 0.015,
            "soup_mushroom_mushroom_onion": 0.015,

            # All onions + 1 other ingredient
            "soup_onion_onion_tomato": 0.015,
            "soup_mushroom_onion_onion": 0.015,
            "soup_broccoli_onion_onion": 0.015,

            # onion soup
            "onion_soup": 0.01
        },
    ]
    for i, (target_recipes_group, recipe_probabilities) in enumerate(zip(target_recipes, recipe_group_menus)):
        name = register_no_deadline_layout_with_menu(
            "simple_kitchen",
            f"menu1_{i}",
            recipe_probabilities,
            target_recipes_group
        )
        stage_env = registry.make(name, backend="jax")
        stage_env.reset(seed=0)

        stage_expectation = [recipe_probabilities[r] * config.num_envs for r in target_recipes_group]
        stage_found = [0 for _ in target_recipes_group]

        # Create trainer and save initial parameters
        stage_init, stage_update = make_trainer(config, net, stage_env, 100000, stage_ts, stage_r)
        stage_ts, stage_r = stage_init(jax.random.key(config.seed))
        stage_window = [0.0, 0]
        os.makedirs(os.path.join(config.out_dir, "stage_2", f"menu1_{i}"), exist_ok=True)
        stage_path = os.path.join(config.out_dir, "stage_2", f"menu1_{i}", "ckpt_0000.msgpack")
        save_params(stage_ts.params, stage_path)
        stage_updates = 0

        # Train
        while any(f < e for f, e in zip(stage_found, stage_expectation)):
            if stage_updates > config.stage_2_max_updates:
                raise RuntimeError(f"Stage 2 failed to reach threshold {config.num_envs} after {config.stage_2_max_updates} updates.")
            stage_ts, stage_r, s = stage_update(stage_ts, stage_r)
            stage_window[0] += float(s["ep_return_sum"])
            stage_window[1] += int(s["ep_count"])
            if stage_updates % config.checkpoint_every == 0:
                ret = stage_window[0] / stage_window[1] if stage_window[1] else float("nan")
                stage_window = [0.0, 0]
                p = os.path.join(config.out_dir, "stage_2", f"menu1_{i}", f"ckpt_{stage_updates:04d}.msgpack")
                save_params(stage_ts.params, p)
                print(f"Stage 2.{i} update {stage_updates:5d} ep_return {ret:8.2f} ent {float(s['ent']):.3f} vf {float(s['vf']):.3f}", flush=True)
                for j, recipe in enumerate(target_recipes_group):
                    print(f"Stage 2.{i} recipes completed: {recipe}: {s['recipes_completed'][recipe]} (target: {stage_expectation[j]})", flush=True)
                    stage_found[j] = s['recipes_completed'][recipe]
                print(f"Completed Recipes: {', '.join([f'{key}: {s['recipes_completed'][key]}' for key in s['recipes_completed'].keys() if s['recipes_completed'][key] > 0])}", flush=True)
                print("", flush=True)
            stage_updates += 1

        stage_2_final_path = os.path.join(config.out_dir, "stage_2", f"menu1_{i}", "ckpt_final.msgpack")
        save_params(stage_ts.params, stage_2_final_path)

        print("", flush=True)
        print(f"---- Stage 2.{i}: Complete ----", flush=True)
        print("", flush=True)

    stage_2_final_path = os.path.join(config.out_dir, "stage_2", "ckpt_final.msgpack")
    save_params(stage_ts.params, stage_2_final_path)
    print("", flush=True)
    print("---- Stage 2: Complete ----", flush=True)
    print("", flush=True)

    # recipe_order = [
    #     "onion_soup",
    #     "soup_onion_onion_tomato",
    #     "soup_mushroom_onion_onion",
    #     "soup_broccoli_onion_onion",
    #     "soup_onion_tomato_tomato",
    #     "soup_mushroom_mushroom_onion",
    #     "soup_broccoli_broccoli_onion",
    #     "tomato_soup",
    #     "soup_mushroom_mushroom_mushroom",
    #     "soup_broccoli_broccoli_broccoli",
    #     "soup_broccoli_mushroom_onion",
    #     "soup_mushroom_onion_tomato",
    #     "soup_broccoli_onion_tomato",
    #     "soup_mushroom_tomato_tomato",
    #     "soup_broccoli_tomato_tomato",
    #     "soup_mushroom_mushroom_tomato",
    #     "soup_broccoli_broccoli_tomato",
    #     "soup_broccoli_mushroom_mushroom",
    #     "soup_broccoli_broccoli_mushroom",
    #     "soup_broccoli_mushroom_tomato",
    # ]

    # for i in range(1, len(recipe_order)):
    #     stage_cooked = 0
    #     recipe_probabilities = {recipe_order[i]: 0.5}
    #     for j in range(i):
    #         recipe_probabilities[recipe_order[j]] = 0.5 / i
    #     name = register_no_deadline_layout_with_menu(
    #         "simple_kitchen",
    #         f"menu1_{i}",
    #         recipe_probabilities,
    #         [recipe_order[i]]
    #     )
    #     stage_env = registry.make(name, backend="jax")
    #     stage_env.reset(seed=0)

    #     # Create trainer and save initial parameters
    #     stage_init, stage_update = make_trainer(config, net, stage_env, 100000, stage_ts, stage_r)
    #     stage_ts, stage_r = stage_init(jax.random.key(config.seed))
    #     stage_window = [0.0, 0]
    #     os.makedirs(os.path.join(config.out_dir, "stage_2", f"menu1_{i}"), exist_ok=True)
    #     stage_path = os.path.join(config.out_dir, "stage_2", f"menu1_{i}", "ckpt_0000.msgpack")
    #     save_params(stage_ts.params, stage_path)
    #     stage_updates = 0
    #     while stage_cooked < config.num_envs / 2:
    #         if stage_updates > config.stage_2_max_updates:
    #             raise RuntimeError(f"Stage 2 failed to reach threshold {config.stage_2_threshold} after {config.stage_2_max_updates} updates.")
    #         stage_ts, stage_r, s = stage_update(stage_ts, stage_r)
    #         stage_window[0] += float(s["ep_return_sum"])
    #         stage_window[1] += int(s["ep_count"])
    #         if stage_updates % config.checkpoint_every == 0:
    #             ret = stage_window[0] / stage_window[1] if stage_window[1] else float("nan")
    #             stage_window = [0.0, 0]
    #             p = os.path.join(config.out_dir, "stage_2", f"menu1_{i}", f"ckpt_{stage_updates:04d}.msgpack")
    #             save_params(stage_ts.params, p)
    #             print(f"Stage 2.{i} ({recipe_order[i]}) update {stage_updates:5d} ep_return {ret:8.2f} ent {float(s['ent']):.3f} vf {float(s['vf']):.3f}", flush=True)
    #             print(f"Stage 2.{i} ({recipe_order[i]}) recipes completed: {s['recipes_completed'][recipe_order[i]]}", flush=True)
    #             stage_cooked = s['recipes_completed'][recipe_order[i]]
    #         stage_updates += 1

    #     # Save the final parameters from stage 2.{i}
    #     stage_2_final_path = os.path.join(config.out_dir, "stage_2", f"menu1_{i}", "ckpt_final.msgpack")
    #     save_params(stage_ts.params, stage_2_final_path)

    # # Save the final parameters from stage 2
    # stage_1_final_path = os.path.join(config.out_dir, "stage_2", "ckpt_final.msgpack")
    # save_params(stage_ts.params, stage_1_final_path)
    # print("", flush=True)
    # print("---- Stage 2: Complete ----", flush=True)
    # print("", flush=True)

    # Stage 3: Generalizing to a new larger layout
    #
    # The third stage of training is to generalize to a new larger layout.  In preliminary
    # training I realized that if I just train the agent to start with the full "kitchen"
    # layout, it would never actually learn how to do anything because the layout is too
    # large.  Therefore, the idea here is that if I have the agent start with the 
    # simple kitchen and then move to the full kitchen, the agent may be able to generalize
    # to the larger layout.
    print("", flush=True)
    print("---- Stage 3: Generalizing to a new larger layout ----", flush=True)
    print("", flush=True)

    # stage_3_reward = -1.0
    # stage_3_name = register_no_deadline_layout("kitchen", "menu1")
    # stage_3_env = registry.make(stage_3_name, backend="jax")
    # stage_3_env.reset(seed=0)

    # # Create trainer and save initial parameters
    # stage_3_init, stage_3_update = make_trainer(config, net, stage_3_env, 100000, stage_2_ts, stage_2_r)
    # stage_3_ts, stage_3_r = stage_3_init(jax.random.key(config.seed))
    # stage_3_window = [0.0, 0]
    # os.makedirs(os.path.join(config.out_dir, "stage_3"), exist_ok=True)
    # stage_3_path = os.path.join(config.out_dir, "stage_3", "ckpt_0000.msgpack")
    # save_params(stage_3_ts.params, stage_3_path)
    # stage_3_updates = 0
    # while stage_3_reward < config.stage_3_threshold:
    #     if stage_3_updates > config.stage_3_max_updates:
    #         raise RuntimeError(f"Stage 3 failed to reach threshold {config.stage_3_threshold} after {config.stage_3_max_updates} updates.")
    #     stage_3_ts, stage_3_r, s = stage_3_update(stage_3_ts, stage_3_r)
    #     stage_3_window[0] += float(s["ep_return_sum"])
    #     stage_3_window[1] += int(s["ep_count"])
    #     if update % config.checkpoint_every == 0:
    #         ret = stage_3_window[0] / stage_3_window[1] if stage_3_window[1] else float("nan")
    #         stage_3_window = [0.0, 0]
    #         p = os.path.join(config.out_dir, "stage_3", f"ckpt_{update:04d}.msgpack")
    #         save_params(stage_3_ts.params, p)
    #         print(f"Stage 3 update {update:5d} ep_return {ret:8.2f} ent {float(s['ent']):.3f} vf {float(s['vf']):.3f}", flush=True)
    #         if not math.isnan(ret):
    #             stage_3_reward = ret
    #     update += 1
    #     stage_3_updates += 1

    # Stage 4: Generalizing to multiple active orders
    #
    # In the first three stages, there is exactly one active order at a time.
    # In this stage, we will increase the maximum number of active orders to 3.  Each
    # order will still have an unlimited time limit, but the orders will come in
    # probabilistically (always having at least one active order).  This stage
    # should ensure that the agent can generalize to multiple active orders, while
    # still being able to cook and deliver all of the recipes in the game.
    print("", flush=True)
    print("---- Stage 4: Generalizing to multiple active orders ----", flush=True)
    print("", flush=True)

    # TODO: Implement stage 4 training.


    # Stage 5: Introducing time limits on orders
    #
    # So far, the agent can exist in a sort of la-la-land where orders can
    # be completed at any time.  In this stage, we will introduce time limits on orders.
    # Initially starting with a very generous time limit, and then gradually
    # decreasing the time limit until it reaches the final time limit of 45 seconds.
    # This should be the final stage of training, and should ensure that the agent
    # can actually complete in our overcooked environment
    print("", flush=True)
    print("---- Stage 5: Introducing time limits on orders ----", flush=True)
    print("", flush=True)

    # TODO: Implement stage 5 training.
    # TODO: have history for stage 5 training so we can save the first, middle, and 
    # final checkpoints for stage 5 training for the FCP pool.

    # for u in range(1, config.updates + 1):
    #     ts, r, s = update(ts, r)
    #     window[0] += float(s["ep_return_sum"])
    #     window[1] += int(s["ep_count"])
    #     if u % config.checkpoint_every == 0:
    #         ret = window[0] / window[1] if window[1] else float("nan")
    #         window = [0.0, 0]
    #         p = os.path.join(config.out_dir, f"ckpt_{u:04d}.msgpack")
    #         save_params(ts.params, p)
    #         history.append(HistoryEntry(
    #             update=u,
    #             episode_return=ret,
    #             path=p
    #         ))
    #         sps = u * config.rollout_len * config.num_envs / (time.time() - t0)
    #         print(f"update {u:5d} ep_return {ret:8.2f} ent {float(s['ent']):.3f} vf {float(s['vf']):.3f} {sps:,.0f} env-steps/s", flush=True)
    # with open(os.path.join(config.out_dir, "history.json"), "w") as f:
    #     json.dump([e.to_dict() for e in history], f, indent=1)
    # return ts, history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=96)
    parser.add_argument("--rollout-len", type=int, default=256)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--vf-coefficient", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="self_play_ckpts")
    parser.add_argument("--stage-1-threshold", type=float, default=40.0)
    parser.add_argument("--stage-1-max-updates", type=int, default=2000)
    parser.add_argument("--stage-2-threshold", type=float, default=40.0)
    parser.add_argument("--stage-2-max-updates", type=int, default=2000)
    parser.add_argument("--stage-3-threshold", type=float, default=150.0)
    parser.add_argument("--stage-3-max-updates", type=int, default=2000)
    parser.add_argument("--stage-4-threshold", type=float, default=150.0)
    parser.add_argument("--stage-4-max-updates", type=int, default=2000)
    args = parser.parse_args()
    train(TrainingConfig(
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
        out_dir=args.out_dir,
        stage_1_threshold=args.stage_1_threshold,
        stage_1_max_updates=args.stage_1_max_updates,
        stage_2_threshold=args.stage_2_threshold,
        stage_2_max_updates=args.stage_2_max_updates,
        stage_3_threshold=args.stage_3_threshold,
        stage_3_max_updates=args.stage_3_max_updates,
        stage_4_threshold=args.stage_4_threshold,
        stage_4_max_updates=args.stage_4_max_updates
    ))

if __name__ == "__main__":
    main()
