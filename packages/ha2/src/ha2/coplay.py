"""Collect keyboard coplay with a frozen HA2 partner, or verify a saved session."""

import random
import argparse
import time
from collections import deque
from contextlib import closing

import numpy as np
import pygame
import torch
from cogrid.cogrid_env import CoGridEnv
from cogrid.core.objects import idx_to_object
from common.ui_utilities import draw_orders

from ha2.recording import CoplaySession, replay_records

MOVE_KEYS = {
    pygame.K_w: 0,
    pygame.K_UP: 0,
    pygame.K_s: 1,
    pygame.K_DOWN: 1,
    pygame.K_a: 2,
    pygame.K_LEFT: 2,
    pygame.K_d: 3,
    pygame.K_RIGHT: 3,
}
ACTION_KEYS = {**MOVE_KEYS, pygame.K_e: 4, pygame.K_RETURN: 4, pygame.K_q: 5}
HEADER = 176
# Right, down, left, up. Matches the environment direction ids.
DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0))
INGREDIENTS = {"onion", "tomato", "broccoli", "mushroom"}


class Keyboard:
    """Buffer short taps; repeat held movement only, never held interaction."""

    def __init__(self):
        self.held = {}
        self.pending = deque()

    def clear(self):
        self.held.clear()
        self.pending.clear()

    def event(self, event, elapsed_ms):
        if event.type == pygame.KEYUP:
            self.held.pop(event.key, None)
        elif (
            event.type == pygame.KEYDOWN
            and event.key in ACTION_KEYS
            and event.key not in self.held
            and not getattr(event, "repeat", False)
        ):
            self.held[event.key] = elapsed_ms
            self.pending.append((event.key, elapsed_ms))

    def action(self, elapsed_ms):
        if self.pending:
            key, pressed = self.pending.popleft()
            return ACTION_KEYS[key], {
                "source": "press",
                "key": pygame.key.name(key),
                "queued_ms": elapsed_ms - pressed,
            }
        for key in reversed(self.held):
            if key in MOVE_KEYS:
                return MOVE_KEYS[key], {"source": "held", "key": pygame.key.name(key)}
        return 6, {"source": "idle"}


def get_object(type_id: int) -> str:
    if int(type_id) == -1:
        return ""
    return idx_to_object(int(type_id), scope="overcooked")

def get_state(env: CoGridEnv) -> dict:
    state = env._env_state
    return {
        "inv": np.array(state.agent_inv[:, 0]),
        "pos": np.array(state.agent_pos),
        "dir": np.array(state.agent_dir),
        "pot_pos": np.array(state.extra_state["overcooked.open_pot_positions"]),
        "map": np.array(state.object_type_map),
    }

def subtasks(prev: dict, env: CoGridEnv, rewards: dict, pots: list, hands: list, counter: dict) -> list:
    in_hand = np.array(env._env_state.agent_inv[:, 0])
    pot_locations = {tuple(map(int, pos)): i for i, pos in enumerate(prev["pot_pos"])}
    height, width = prev["map"].shape
    served = []
    for player in range(2):
        prev_item = get_object(int(prev["inv"][player]))
        now = get_object(int(in_hand[player]))
        row, col = (int(v) for v in prev["pos"][player])
        dr, dc = DIRS[int(prev["dir"][player])]
        ahead = (row + dr, col + dc)
        if not (0 <= ahead[0] < height and 0 <= ahead[1] < width):
            continue
        pot = pot_locations.get(ahead)
        item = hands[player]
        if prev_item in INGREDIENTS and now == "" and pot is not None:
            pots[pot].append(player if item is None else item)
            hands[player] = None
        elif prev_item == "plate" and "soup" in now and not now.endswith("stack") and pot is not None:
            hands[player] = pots[pot][:]
            pots[pot] = []
        elif now == "" and isinstance(item, list):
            zone = get_object(prev["map"][ahead])
            if zone in ("delivery_zone", "open_delivery_zone") and max(rewards.values()) > 0:
                counts = [item.count(0), item.count(1)]
                counts[player] += 1
                served.append(counts)
            else:
                counter[ahead] = item
            hands[player] = None
        elif now == "" and item is not None:
            counter[ahead] = item
            hands[player] = None
        elif prev_item == "" and now != "":
            found = counter.pop(ahead, None)
            hands[player] = found if isinstance(found, list) else player
    return served


class View:
    def __init__(self, world, human):
        pygame.init()
        self.world, self.human = world, human
        world.env.render_mode = "rgb_array"
        world.env._sync_objects_from_state()
        h, width = world.env.get_full_render().shape[:2]
        self.screen = pygame.display.set_mode((width * 2, h * 2 + HEADER))
        pygame.display.set_caption("HA2 Human Coplay")
        self.font = pygame.font.Font(None, 23)
        self.clock = pygame.time.Clock()

    def draw(self, status, score, episode, footer):
        w, screen = self.world, self.screen
        frame = w.env.get_full_render()
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.fill((24, 24, 24))
        screen.blit(pygame.transform.scale_by(surface, 2), (0, HEADER))
        draw_orders(
            screen,
            w.env,
            [r.result for r in w.recipes],
            time_limit=w.env.config["orders"]["time_limit"],
        )
        lines = [
            f"Human: Player {self.human + 1} | AI: Player {2 - self.human} | Episode {episode} | Step {int(w.state.time)} | Score {score:.0f}",
            "WASD / arrows: move | E / Enter: interact | Q: toggle",
            f"Space: start / pause | Esc: save and quit | {status}",
            footer,
        ]
        for i, line in enumerate(lines):
            screen.blit(self.font.render(line, True, (240, 240, 240)), (8, 70 + i * 25))
        tile_h = frame.shape[0] * 2 // w.state.height
        tile_w = frame.shape[1] * 2 // w.state.width
        for agent, pos in enumerate(w.state.agent_pos):
            label = "YOU" if agent == self.human else "AI"
            color = (255, 255, 255) if agent == self.human else (130, 220, 255)
            screen.blit(
                self.font.render(label, True, color),
                (int(pos[1]) * tile_w + 4, HEADER + int(pos[0]) * tile_h + 2),
            )
        pygame.display.flip()


class VideoRecorder:
    def __init__(self, path, fps, size):
        import cv2

        self.cv2 = cv2
        self.writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            size,
        )
        if not self.writer.isOpened():
            self.writer.release()
            raise RuntimeError(f"Could not open replay video output: {path}")

    def write(self, surface):
        rgb = pygame.surfarray.array3d(surface).transpose(1, 0, 2)
        self.writer.write(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))

    def close(self):
        self.writer.release()


def collect(args, *, source="human_coplay"):
    session = CoplaySession(
        args.checkpoint,
        args.data_dir,
        args.participant,
        args.human_player,
        args.tick_ms,
        source=source,
        include_intent=args.include_intent,
    )
    keyboard = Keyboard()
    reason, running, paused, finished = "error", True, True, False
    done = []
    try:
        view = View(session.world, session.human)
        session.start(args.seed)
        prev = get_state(session.world.env)
        pot_items = [[] for _ in prev["pot_pos"]]
        in_hand, on_counter = [None, None], {}
        next_tick = time.perf_counter() + args.tick_ms / 1000
        print(f"Recording: {session.path}", flush=True)
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    reason, running = "quit", False
                elif event.type == pygame.WINDOWFOCUSLOST and not finished:
                    paused = True
                    keyboard.clear()
                    session.write(
                        {
                            "type": "pause",
                            "episode": session.episode,
                            "paused": True,
                            "reason": "focus_lost",
                            "elapsed_ms": session.elapsed_ms(),
                        }
                    )
                elif (
                    event.type == pygame.KEYDOWN
                    and event.key == pygame.K_SPACE
                    and not finished
                    and not getattr(event, "repeat", False)
                ):
                    paused = not paused
                    keyboard.clear()
                    next_tick = time.perf_counter() + args.tick_ms / 1000
                    session.write(
                        {
                            "type": "pause",
                            "episode": session.episode,
                            "paused": paused,
                            "reason": "user",
                            "elapsed_ms": session.elapsed_ms(),
                        }
                    )
                elif not paused and not finished:
                    keyboard.event(event, session.elapsed_ms())
            if not running:
                break
            if not paused and not finished and time.perf_counter() >= next_tick:
                tick_started = time.perf_counter()
                action, details = keyboard.action(session.elapsed_ms())
                ended, rewards = session.step(action, details)
                done.extend(subtasks(prev, session.world.env, rewards, pot_items, in_hand, on_counter))
                prev = get_state(session.world.env)
                next_tick = max(tick_started + args.tick_ms / 1000, time.perf_counter())
                if ended:
                    keyboard.clear()
                    paused = True
                    if session.episode >= args.episodes:
                        finished = True
                    else:
                        session.start(args.seed + session.episode)
                        prev = get_state(session.world.env)
                        pot_items = [[] for _ in prev["pot_pos"]]
                        in_hand, on_counter = [None, None], {}
            status = (
                "Finished - data saved"
                if finished
                else ("Paused" if paused else "Recording")
            )
            view.draw(
                status, session.score, session.episode, f"Saved to: {session.path.name}"
            )
            view.clock.tick(60)
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        try:
            session.close(reason)
        finally:
            pygame.quit()
        for a, b in done:
            print(f"player 1: {a}  player 2: {b}  score {a}{b}")
        print(f"Saved: {session.path}", flush=True)
    return session.path


def replay(args):
    view = None
    video = None
    steps, episodes, score, paused = 0, 0, 0.0, False
    done = []
    prev = None
    pot_items, in_hand, on_counter = [], [None, None], {}
    try:
        with closing(replay_records(args.path)) as records:
            for world, row in records:
                if row["type"] == "metadata":
                    human = row["human_agent"]
                elif row["type"] == "reset":
                    score = 0.0
                    prev = get_state(world.env)
                    pot_items = [[] for _ in prev["pot_pos"]]
                    in_hand, on_counter = [None, None], {}
                    if (args.render or args.video) and view is None:
                        view = View(world, human)
                        pygame.display.set_caption("HA2 Coplay Replay")
                        if args.video:
                            video = VideoRecorder(
                                args.video,
                                args.fps,
                                view.screen.get_size(),
                            )
                            print(f"Saving replay video to: {args.video}", flush=True)
                elif row["type"] == "episode_end":
                    episodes += 1
                elif row["type"] == "transition":
                    steps += 1
                    score += row["rewards"][0]
                    if prev is None:
                        raise ValueError("Replay transition occurred before reset.")
                    rewards = dict(enumerate(row["rewards"]))
                    done.extend(
                        subtasks(
                            prev,
                            world.env,
                            rewards,
                            pot_items,
                            in_hand,
                            on_counter,
                        )
                    )
                    prev = get_state(world.env)
                    if view:
                        deadline = time.perf_counter() + 1 / args.fps
                        while True:
                            for event in pygame.event.get():
                                if event.type == pygame.QUIT or (
                                    event.type == pygame.KEYDOWN
                                    and event.key == pygame.K_ESCAPE
                                ):
                                    print(
                                        f"Replay closed after {steps} verified transitions."
                                    )
                                    return
                                if (
                                    event.type == pygame.KEYDOWN
                                    and event.key == pygame.K_SPACE
                                    and not getattr(event, "repeat", False)
                                ):
                                    paused = not paused
                                    deadline = time.perf_counter() + 1 / args.fps
                            view.draw(
                                "Replay paused" if paused else "Replay verified",
                                score,
                                row["episode"],
                                "Recorded actions | Space: pause | Esc: close",
                            )
                            if not paused and time.perf_counter() >= deadline:
                                break
                            view.clock.tick(60)
                        if video:
                            video.write(view.screen)
        print(f"Verified {steps} transitions and {episodes} episode endings.")
    finally:
        if video:
            video.close()
        if view:
            pygame.quit()
        for a, b in done:
            print(f"player 1: {a}  player 2: {b}  score {a}{b}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    play = commands.add_parser(
        "collect", help="Play with the frozen baseline and save a session"
    )
    play.add_argument("--checkpoint", default="checkpoints/ha2-menu20")
    play.add_argument("--data-dir", default="trajectories/ha2-coplay")
    play.add_argument(
        "--participant", default="anonymous", help="Participant code, e.g. p001"
    )
    play.add_argument("--human-player", type=int, choices=(1, 2), default=1)
    play.add_argument("--seed", type=int, default=random.randint(0, 1000000))
    play.add_argument("--episodes", type=int, default=1)
    play.add_argument(
        "--tick-ms", type=int, default=200, help="Milliseconds per game step"
    )
    play.add_argument(
        "--include-intent",
        action="store_true",
        help="Add intent features from intent_path in the checkpoint config",
    )
    watch = commands.add_parser(
        "replay", help="Verify a recording; optionally display it"
    )
    watch.add_argument("path")
    watch.add_argument("--render", action="store_true")
    watch.add_argument("--fps", type=float, default=5)
    watch.add_argument(
        "--video",
        metavar="OUTPUT.mp4",
        help="Save rendered replay frames to an MP4 file (also enables rendering)",
    )
    args = parser.parse_args(argv)
    if args.command == "collect" and (
        args.episodes < 1 or args.tick_ms < 1 or args.seed < 0
    ):
        parser.error("Episodes and tick-ms must be positive; seed must be nonnegative.")
    if args.command == "replay" and args.fps <= 0:
        parser.error("FPS must be positive.")
    if (
        args.command == "replay"
        and args.video
        and not args.video.lower().endswith(".mp4")
    ):
        parser.error("--video output must use the .mp4 extension.")
    torch.set_num_threads(1)
    if args.command == "collect":
        collect(args)
    else:
        replay(args)


if __name__ == "__main__":
    main()
