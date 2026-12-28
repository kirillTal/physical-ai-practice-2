
"""Практика 2. Запускать в отдельном процессе для каждой модели."""
from pathlib import Path
import csv, json, os, random, sys, time, statistics, subprocess
from datetime import datetime, timezone
import jax
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from mujoco_playground.config import manipulation_params
from rsl_rl.runners import OnPolicyRunner
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

jax.config.update("jax_default_matmul_precision", "highest")
ENV_NAME = "PandaPickCube"

ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"
INIT_NOISE_STD = 1.0


def build_runner_cfg(obs_size) -> dict:
    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    _policy = cfg.pop("policy", {})
    cfg["actor"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": ACTOR_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
        },
    }
    cfg["critic"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
    }
    if isinstance(obs_size, dict):
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["privileged_state"]}
    else:
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["state"]}
    return cfg

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inference(policy, folder):
    # По inference.py. Во всех экспериментах оцениваем в одной исходной среде.
    config = registry.get_default_config(ENV_NAME)
    env = registry.load(ENV_NAME, config=config)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    episodes = []
    for seed in range(42, 52):
        state = reset(jax.random.PRNGKey(seed))
        peak = float(state.data.qpos[11])
        for t in range(config.episode_length):
            obs = state.obs["state"] if isinstance(state.obs, dict) else state.obs
            with torch.no_grad():
                a = policy({"state": wrapper_torch._jax_to_torch(obs)}).clip(-1., 1.)
            state = step(state, wrapper_torch._torch_to_jax(a.flatten()))
            peak = max(peak, float(state.data.qpos[11]))
            if bool(state.done):
                break
        box = np.asarray(state.data.qpos[9:12], dtype=float)
        distance = float(np.linalg.norm(np.asarray(state.info["target_pos"]) - box))
        if not np.isfinite(distance):
            raise ValueError(f"Нечисловая ошибка в эпизоде {seed}")
        episodes.append(dict(seed=seed, steps=t+1, distance_m=distance, max_z_m=peak,
                             reached=int(state.info["reached_box"]), lifted=int(peak > .2),
                             success=int(distance < .05)))
        print(f"seed={seed}: {distance:.4f} м, успех={episodes[-1]['success']}", flush=True)
    table(folder / "episodes.csv", episodes)
    return episodes


def plot(folder, curve, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 3.7), layout="constrained")
    x, y = zip(*curve)
    ax.plot(x, y, lw=1.2, color="#19687b")
    for i in json.loads((folder/"trained.json").read_text()).get("resumed_after", []):
        if i < x[-1]:
            ax.axvline(i, color="#7b6971", ls="--", lw=1)
            ax.text(i, .03, " продолжение", transform=ax.get_xaxis_transform(), fontsize=8, rotation=90)
    ax.scatter(x[-1], y[-1], color="#d35530", zorder=3)
    ax.set(title=f"{name}   ·   финальная награда {y[-1]:.2f}",
           xlabel="Итерация PPO", ylabel="Train/mean_reward")
    ax.grid(axis="y", alpha=.22)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder / "reward.png", dpi=155)
    plt.close(fig)


def reward_series(folder):
    """При перекрытии журналов приоритет у новой попытки с её первой итерации."""
    points = {}
    parts = []
    for event in folder.glob("events.out.tfevents.*"):
        stream = EventAccumulator(str(event), size_guidance={"scalars": 0}).Reload()
        tags = stream.Tags()["scalars"]
        if "Train/mean_reward" not in tags:
            continue
        rewards = stream.Scalars("Train/mean_reward")
        # У тегов с суффиксом /time ось X измеряется в секундах.
        # Perf/total_fps записывается с первой итерации даже без готовых эпизодов.
        steps = stream.Scalars("Perf/total_fps")[0].step
        parts.append((rewards[0].wall_time, steps, rewards))
    for _, first, rewards in sorted(parts):
        points = {i: v for i, v in points.items() if i < first}
        points.update({e.step: e.value for e in rewards})
    return sorted(points.items())


def refresh_curve(folder):
    """Пересобрать кривую завершённого опыта без повторного обучения и инференса."""
    result = json.loads((folder / "result.json").read_text())
    curve = reward_series(folder)
    assert curve[-1] == (result["iters"] - 1, result["mean_reward"])
    assert all(np.isfinite(v) for _, v in curve)
    assert statistics.mean(v for _, v in curve[-50:]) == result["tail_mean"]
    assert statistics.mean(v for _, v in curve[-100:-50]) == result["prev_mean"]
    table(folder/"curve.csv", [dict(iteration=i,mean_reward=v) for i,v in curve])
    plot(folder, curve, result["name"])
    print(f'{result["name"]}: {len(curve)} точек из TensorBoard')


def recover(folder, runner, last, device):
    """Восстановить только согласованные модель, оптимизатор, журнал и время."""
    import re
    candidates = {int(f.stem[6:]): f for f in folder.glob("model_*.pt")
                  if f.stem[6:].isdigit() and 0 < int(f.stem[6:]) <= last}
    if not candidates:
        return 0, 0., [], False
    curve = dict(reward_series(folder))
    old_log = folder / "train.log"
    legacy = {}
    if old_log.exists():
        for i, h, m, sec in re.findall(
                r"Learning iteration (\d+)/\d+.*?Time elapsed:\s*(\d+):(\d+):(\d+)",
                old_log.read_text(errors="replace"), flags=re.S):
            legacy[int(i)] = int(h)*3600 + int(m)*60 + int(sec)
    for i, path in sorted(candidates.items(), reverse=True):
        if i not in curve or not np.isfinite(curve[i]):
            continue
        try:
            data = torch.load(path, weights_only=True, map_location=device)
        except Exception as exc:
            print(f"Чекпоинт {path.name} не читается ({type(exc).__name__})", flush=True)
            continue
        if data.get("iter") != i:
            continue
        info = data.get("infos") or {}
        seconds = info.get("active_seconds", legacy.get(i))
        if seconds is None:
            continue
        runner.alg.load(data, load_cfg=None, strict=True)
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        runner.current_learning_iteration = i + 1
        if "torch_rng" in info:
            torch.set_rng_state(info["torch_rng"].cpu())
        if device.startswith("cuda") and "cuda_rng" in info:
            torch.cuda.set_rng_state(info["cuda_rng"].cpu(), device)
        print(f"Загружен {path.name}. Выполнено {i+1} из {last+1} итераций.", flush=True)
        return i + 1, seconds, info.get("resumed_after", []) + [i], info.get("log_time", True)
    print("Нет целого чекпоинта с наградой и временем. Начинаю опыт заново.", flush=True)
    return 0, 0., [], False


def safe_load(runner, checkpoint, device, last):
    data = torch.load(checkpoint, weights_only=True, map_location=device)
    assert data["iter"] == last
    runner.alg.load(data, load_cfg=None, strict=True)


def run(folder, p, device):
    gpu = device.startswith("cuda")
    if gpu:
        assert torch.cuda.is_available() and jax.default_backend() == "gpu"
        assert "T4" in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
    else:
        assert p["name"] == "test" and p["iters"] < 10
        torch.set_num_threads(2)
    random.seed(p["seed"])
    np.random.seed(p["seed"])
    torch.manual_seed(p["seed"])
    env_cfg = registry.get_default_config(ENV_NAME)
    env_cfg.reward_config.scales.update(p["change"])
    env = registry.load(ENV_NAME, config=env_cfg)
    cfg = build_runner_cfg(env.observation_size)
    cfg.update(seed=p["seed"], max_iterations=p["iters"], save_interval=50)
    last = p["iters"] - 1
    checkpoint = folder / f"model_{last}.pt"
    done = folder / "trained.json"
    if not done.exists():
        for name, expected in [("config.json",cfg), ("env.json",env_cfg.to_dict())]:
            destination = folder/name
            if destination.exists():
                assert json.loads(destination.read_text()) == expected, f"Отличается {name}"
            else:
                save(destination, expected)
        versions = folder/"versions.txt"
        if versions.exists():
            versions = folder/f"versions_{time.time_ns()}.txt"
        versions.write_text(subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True))
    wrapper = wrapper_torch.RSLRLBraxWrapper(
        env, num_actors=1 if done.exists() else p["envs"], seed=p["seed"],
        episode_length=env_cfg.episode_length, action_repeat=1, device_rank=0 if gpu else None)
    wrapper.cfg = {}
    wrapper.device = torch.device(device)
    runner = OnPolicyRunner(wrapper, cfg, str(folder), device=device)
    if not done.exists():
        first, prior, history, log_time = recover(folder, runner, last, device)
        if first == 0 and (any(folder.glob("model_*.pt")) or any(folder.glob("events.out.*"))):
            archive = folder / ("partial_" + str(time.time_ns()))
            archive.mkdir()
            for glob in ("model_*.pt", "events.out.*", "train*.log"):
                for f in folder.glob(glob):
                    f.rename(archive/f.name)
        if first == p["iters"]:
            save(done, dict(seconds=prior, hardware=torch.cuda.get_device_name(0) if gpu else "CPU",
                            resumed_after=history, log_time=log_time))
    if not done.exists():
        # Полный лог в файле, короткая сводка в Colab.
        from contextlib import redirect_stdout
        logname = "train.log" if not (folder/"train.log").exists() else f"train_{first}_{time.time_ns()}.log"
        with (folder/logname).open("w") as log:
            original = runner.logger.log
            def progress(**kw):
                with redirect_stdout(log):
                    original(**kw)
                i = kw["it"]
                if i % 25 == 0 or i == last:
                    log.flush()
                    r = runner.logger.rewbuffer
                    m = f"{statistics.mean(r):.2f}" if r else "—"
                    print(f"{p['name']}  {i+1}/{p['iters']}  mean_reward={m}  {time.perf_counter()-start:.0f} с", flush=True)
            runner.logger.log = progress
            def save_progress(path, infos=None):
                state = runner.alg.save()
                elapsed = prior + time.perf_counter() - start
                info = dict(active_seconds=elapsed, resumed_after=history,
                            log_time=log_time, torch_rng=torch.get_rng_state())
                if gpu:
                    info["cuda_rng"] = torch.cuda.get_rng_state(device)
                state.update(iter=runner.current_learning_iteration, infos=info)
                log.flush()
                runner.logger.writer.flush()
                tmp = Path(path).with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(path)
            runner.save = save_progress
            start = time.perf_counter()
            runner.learn(num_learning_iterations=p["iters"]-first, init_at_random_ep_len=False)
            elapsed = prior + time.perf_counter() - start
        assert checkpoint.is_file()
        save(done, dict(seconds=elapsed, resumed_after=history, log_time=log_time, hardware=torch.cuda.get_device_name(0) if gpu else "CPU"))
    meta = json.loads(done.read_text())
    curve = reward_series(folder)
    assert curve[-1][0] == last and all(np.isfinite(v) for _,v in curve)
    table(folder/"curve.csv", [dict(iteration=i,mean_reward=v) for i,v in curve])
    plot(folder, curve, p["name"])
    safe_load(runner, checkpoint, device, last)
    episodes = inference(runner.get_inference_policy(device=device), folder)
    result = dict(**p, **meta, mean_reward=curve[-1][1], checkpoint=checkpoint.name,
                  first=curve[0][1], tail_mean=statistics.mean(v for _,v in curve[-50:]),
                  prev_mean=statistics.mean(v for _,v in curve[-100:-50]) if len(curve)>=100 else None,
                  median_cm=100*statistics.median(e["distance_m"] for e in episodes),
                  **{k:sum(e[k] for e in episodes) for k in ("success","lifted","reached")})
    save(folder/"result.json", result)
    print(f"{p['name']}: SR = {result['success']}/10", flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2] == "--curve":
        refresh_curve(folder)
    else:
        run(folder, json.loads((folder/"settings.json").read_text()), sys.argv[2])
