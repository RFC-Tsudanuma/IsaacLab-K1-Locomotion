import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


MDP = (
    Path(__file__).resolve().parents[1]
    / "source/isaaclab_k1_locomotion/isaaclab_k1_locomotion/tasks/manager_based/win_the_ball/mdp"
)


def load_module(name):
    envs = types.ModuleType("isaaclab.envs")
    envs.ManagerBasedRLEnv = object
    managers = types.ModuleType("isaaclab.managers")
    managers.SceneEntityCfg = lambda name: types.SimpleNamespace(name=name)
    with patch.dict(sys.modules, {"isaaclab.envs": envs, "isaaclab.managers": managers}):
        spec = importlib.util.spec_from_file_location(name, MDP / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class MovingCurriculumTest(unittest.TestCase):
    def test_forward_speed_bias_and_reward_do_not_affect_other_directions(self):
        prefix = "test_tasks"
        walk_commands = types.ModuleType(f"{prefix}.walk_kick.mdp.commands")

        class KickDirectionCommand:
            def _resample_command(self, env_ids):
                self.command[env_ids, 2] = 1.2

        walk_commands.KickDirectionCommand = KickDirectionCommand
        walk_commands.BallFollowVelocityCommand = object
        walk_rewards = types.ModuleType(f"{prefix}.walk_kick.mdp.rewards")
        walk_rewards.kick_velocity_scaled = lambda env, **kwargs: torch.ones(3)
        kick_state = types.ModuleType(f"{prefix}.walk_kick.mdp.kick_state")
        kick_state._foot_body_ids = lambda *args: None
        kick_state.kick_state = lambda *args, **kwargs: None
        math_module = types.ModuleType("isaaclab.utils.math")
        math_module.quat_apply_inverse = lambda *args: None
        math_module.yaw_quat = lambda *args: None
        modules = {
            walk_commands.__name__: walk_commands,
            walk_rewards.__name__: walk_rewards,
            kick_state.__name__: kick_state,
            math_module.__name__: math_module,
        }
        with patch.dict(sys.modules, modules):
            def load(name):
                spec = importlib.util.spec_from_file_location(
                    f"{prefix}.win_the_ball.mdp.{name}", MDP / f"{name}.py"
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
            commands = load("commands")
            rewards = load("rewards")

        n = 4000
        command = object.__new__(commands.WinTheBallForwardBiasedKickDirectionCommand)
        command.device = "cpu"
        command.cfg = types.SimpleNamespace(target_speed_range=(0.8, 2.0))
        command.command = torch.zeros(n, 3)
        command._is_side_command = torch.zeros(n, dtype=torch.bool)
        command._is_rear_command = torch.zeros(n, dtype=torch.bool)
        command._is_straight_rear_command = torch.zeros(n, dtype=torch.bool)
        command._robot_yaw = lambda ids: torch.zeros(len(ids))
        command._relative_command_angle = lambda ids: torch.zeros(len(ids))
        # Skip the full parent's resampling logic to isolate the distribution override.
        with patch.object(commands.WinTheBallKickDirectionCommand, "_resample_command",
                          lambda self, ids: self.command.__setitem__((ids, 2), 1.2)):
            torch.manual_seed(7)
            command._resample_command(torch.arange(n))
        self.assertTrue(torch.all((command.command[:, 2] >= 0.8) & (command.command[:, 2] <= 2.0)))
        self.assertAlmostEqual(command.command[:, 2].mean().item(), 1.6, delta=0.03)

        command.command = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 2.0], [0.0, 0.0, 2.0]])
        command._is_side_command = torch.tensor([False, False, True])
        command._is_rear_command = torch.tensor([False, False, False])
        env = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_term=lambda _: command))
        weighted = rewards.forward_weighted_kick_velocity(env, 0.25, 0.5, 0.8)
        self.assertTrue(torch.allclose(weighted, torch.tensor([1.0, 2.0, 1.0])))

    def test_incoming_velocity_alone_does_not_count_as_contact(self):
        math_module = types.ModuleType("isaaclab.utils.math")
        math_module.quat_apply = lambda *args: None
        math_module.quat_apply_inverse = lambda *args: None
        kick_state_path = MDP.parent.parent / "walk_kick/mdp/kick_state.py"
        with patch.dict(sys.modules, {"isaaclab.utils.math": math_module}):
            spec = importlib.util.spec_from_file_location("kick_state_test", kick_state_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        left = torch.zeros(4, 4, 1, 1, 3)
        right = torch.zeros_like(left)
        left[1:, 0, 0, 0, 0] = 1.0
        detected = module._moving_ball_touch(
            torch.tensor([1.0, 0.3, 0.1, 0.3]), left, right,
            torch.tensor([False, False, False, True]),
        )
        self.assertEqual(detected.tolist(), [False, True, False, False])
        with self.assertRaises(RuntimeError):
            module._moving_ball_touch(torch.zeros(1), None, right, torch.tensor([False]))

    def test_rear_gate_and_moving_stages_use_only_eligible_episodes(self):
        curriculum = load_module("curriculums")
        command = types.SimpleNamespace(_is_rear_command=torch.tensor([True, True, False]))
        env = types.SimpleNamespace(
            episode_length_buf=torch.ones(3, dtype=torch.long),
            common_step_counter=0,
            command_manager=types.SimpleNamespace(get_term=lambda _: command),
            _win_ball_direction_curriculum={"stage": 1},
            _win_ball_episode_moving_stage=torch.zeros(3, dtype=torch.long),
            _kick_latch_state={
                "kick_done": torch.tensor([True, True, True]),
                "tau_direction_frozen": torch.tensor([0.0, 0.0, 0.0]),
            },
        )
        ids = torch.arange(3)
        opts = dict(metric_window_episodes=2, hold_iterations=1, steps_per_iteration=1)
        update = lambda: curriculum.moving_ball_curriculum(env, ids, **opts)
        self.assertEqual(update()["eligible_episodes"], 0)
        env._win_ball_direction_curriculum["stage"] = 2
        self.assertEqual(update()["success_rate"], 1.0)
        env.common_step_counter = 1
        self.assertEqual(update()["stage"], 1)

        # Old static episodes cannot advance the newly unlocked moving stage.
        env.common_step_counter = 2
        self.assertEqual(update()["eligible_episodes"], 0)
        env._win_ball_episode_moving_stage[:] = torch.tensor([1, 1, 0])
        env._kick_latch_state["tau_direction_frozen"][1] = 0.5
        self.assertEqual(update()["success_rate"], 0.5)
        env._kick_latch_state["tau_direction_frozen"][1] = 0.0
        self.assertEqual(update()["success_rate"], 1.0)
        env.common_step_counter = 3
        self.assertEqual(update()["stage"], 2)
        for stage in range(2, 5):
            env._win_ball_episode_moving_stage[:] = torch.tensor([stage, stage, 0])
            env.common_step_counter += 1
            self.assertEqual(update()["stage"], stage)
            env.common_step_counter += 1
            self.assertEqual(update()["stage"], stage + 1)
        env._win_ball_episode_moving_stage[:] = torch.tensor([5, 5, 0])
        env.common_step_counter += 10
        update()
        env.common_step_counter += 10
        result = update()
        self.assertEqual(result["stage"], 5)
        self.assertAlmostEqual(result["incoming_speed_mps"], 1.0)

    def test_spawn_is_mixed_and_rolls_toward_robot(self):
        events = load_module("events")
        n = 4000
        state = torch.zeros(n, 13)
        robot = types.SimpleNamespace(data=types.SimpleNamespace(
            root_pos_w=torch.zeros(n, 3),
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        ))
        ball = types.SimpleNamespace(data=types.SimpleNamespace(default_root_state=state))
        ball.write_root_state_to_sim = lambda value, env_ids: setattr(ball, "written", value)

        class Scene(dict):
            env_origins = torch.zeros(n, 3)

        env = types.SimpleNamespace(
            scene=Scene(robot=robot, soccer_ball=ball), num_envs=n, device="cpu",
            _win_ball_moving_curriculum={"stage": 3},
        )
        torch.manual_seed(7)
        events.reset_ball_in_front_rectangle(env, torch.arange(n))
        written = ball.written
        moving = env._win_ball_episode_moving_stage == 3
        self.assertTrue(0.47 < moving.float().mean().item() < 0.53)
        self.assertTrue(torch.allclose(written[moving, 7:9].norm(dim=1), torch.full((moving.sum(),), 0.6)))
        self.assertTrue(torch.all((written[moving, :2] * written[moving, 7:9]).sum(dim=1) < 0))
        self.assertTrue(torch.all(written[~moving, 7:] == 0))
        self.assertTrue(torch.allclose(written[moving, 10], -written[moving, 8] / 0.11))
        self.assertTrue(torch.allclose(written[moving, 11], written[moving, 7] / 0.11))


if __name__ == "__main__":
    unittest.main()
