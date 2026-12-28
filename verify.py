"""Пересчёт метрик Практики 2 из архива Colab без распаковки и без GPU."""
import argparse
import csv
import io
import json
import math
import statistics
import zipfile

PLAN = [
    dict(name=name, iters=iters, envs=4096, seed=1, change=change)
    for name, iters, change in [
        ("baseline", 1001, {}),
        ("max_iters_500", 500, {}),
        ("box_target_strong", 1001, {"box_target": 40.0}),
        ("qpos_strong", 1001, {"robot_target_qpos": 30.0}),
        ("gripper_off", 1001, {"gripper_box": 0.0}),
    ]
]
SCALES = dict(gripper_box=4, box_target=8, no_floor_collision=0.25, robot_target_qpos=0.3)
FILES = {"plan.json", "README.md", "runner.py", "requirements.txt", "summary.csv"}
FILES.update(p["name"] + "/" + f for p in PLAN for f in (
    "settings.json", "config.json", "env.json", "episodes.csv", "curve.csv", "reward.png", "result.json"
))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(archive):
    with zipfile.ZipFile(archive) as z:
        names = [f.filename for f in z.infolist() if not f.is_dir()]
        require(len(names) == len(FILES) and set(names) == FILES, "Неверный состав архива")
        require(sum(f.file_size for f in z.infolist()) < 50_000_000, "Слишком большой архив")
        require(not z.testzip(), "Повреждение ZIP")
        def read(name):
            return json.loads(z.read(name))
        def rows(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))

        require(read("plan.json")["plan"] == PLAN, "План отличается от исходного")
        summary = rows("summary.csv")
        require(len(summary) == len(PLAN), "Нужны пять строк в сводной таблице")
        report = z.read("README.md").decode()
        for p, row in zip(PLAN, summary):
            d = p["name"] + "/"
            def check(ok, message):
                require(ok, d + message)
            result = read(d + "result.json")
            check(read(d + "settings.json") == p and all(result[k] == v for k, v in p.items()), "настройки")
            cfg, env = read(d + "config.json"), read(d + "env.json")
            check(cfg["max_iterations"] == p["iters"] and cfg["seed"] == 1 and
                  cfg["num_steps_per_env"] == 40 and cfg["save_interval"] == 50, "параметры PPO")
            check(env["reward_config"]["scales"] == {**SCALES, **p["change"]}, "веса наград")
            check(env["episode_length"] == 150, "длина эпизода")
            if p["name"] == "baseline":
                base_cfg, base_env = cfg, env
                baseline = result
            check(cfg == dict(base_cfg, max_iterations=p["iters"]), "посторонние изменения PPO")
            check(dict(env, reward_config=base_env["reward_config"]) == base_env, "изменения среды")
            check(result["hardware"] in ("Tesla T4", "NVIDIA T4", "T4"), "нужен T4")
            check(0 < result["seconds"] < math.inf, "время")
            last = p["iters"] - 1
            check(result["checkpoint"] == f"model_{last}.pt", "имя чекпоинта")
            curve = rows(d + "curve.csv")
            xs = [int(r["iteration"]) for r in curve]
            ys = [float(r["mean_reward"]) for r in curve]
            check(len(xs) >= 100 and 0 <= xs[0] and sorted(set(xs)) == xs and xs[-1] == last,
                  "номера итераций")
            # До окончания первого эпизода (150 шагов) может пройти до 3 полных итераций.
            warmup = {start + step for start in [0] + [i+1 for i in result.get("resumed_after", [])]
                      for step in range(3)}
            missing = set(range(p["iters"])) - set(xs)
            check(missing <= warmup, "разрыв кривой вне первых итераций каждого сеанса")
            check(all(map(math.isfinite, ys)), "награда не является конечным числом")
            check(z.read(d + "reward.png").startswith(b"\x89PNG\r\n\x1a\n"), "изображение")
            episodes = rows(d + "episodes.csv")
            check([int(e["seed"]) for e in episodes] == list(range(42, 52)), "seed инференса")
            distances = []
            for e in episodes:
                distance, peak = float(e["distance_m"]), float(e["max_z_m"])
                distances.append(distance)
                check(0 <= distance < math.inf and math.isfinite(peak), "координаты")
                check(1 <= int(e["steps"]) <= 150 and e["reached"] in ("0", "1"), "эпизод")
                check(int(e["success"]) == (distance < 0.05), "порог успеха")
                check(int(e["lifted"]) == (peak > 0.2), "порог подъёма")
            for key in ("success", "lifted", "reached"):
                check(result[key] == sum(int(e[key]) for e in episodes), key)
            check(result["mean_reward"] == ys[-1] and result["first"] == ys[0], "края кривой")
            check(result["prev_mean"] == statistics.mean(ys[-100:-50]) and
                  result["tail_mean"] == statistics.mean(ys[-50:]), "средние награды")
            check(math.isclose(result["median_cm"], 100 * statistics.median(distances)), "медиана")
            check(all(row[k] == str(v) for k, v in result.items()), "сводная таблица")
            dr = ys[-1] - baseline["mean_reward"]
            ds = 10 * (result["success"] - baseline["success"])
            metrics = f'||{ys[-1]:.2f}|{result["success"]}/10|{dr:+.2f}|{ds:+d}|{result["seconds"]/60:.1f}|'
            check(any(d + "episodes.csv" in line and metrics in line for line in report.splitlines()),
                  "цифры в отчёте")
            check("(" + d + "reward.png)" in report, "ссылка на график")
            print(f'{p["name"]:20s}  mean_reward {ys[-1]:8.2f}   SR {result["success"]}/10')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Путь к файлу practice2.zip")
    verify(parser.parse_args().archive)
    print("Проверены пять экспериментов и 50 эпизодов.")
