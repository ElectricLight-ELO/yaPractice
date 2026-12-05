# yaPractice

Лабораторная 2. Параметры обучения в data-centric архитектуре на примере PandaPickCube.

Проект обучает политику управления манипулятором Franka Emika Panda в среде MuJoCo Playground. Обучение выполняется алгоритмом PPO через RSL-RL, среда и число параллельных симуляций задаются конфигурацией, а не правилами в коде.

## Быстрый запуск

```bash
python3 train.py
python3 train.py --num_envs 2048 --max_iters 500
python3 train.py --gripper_box 8.0 --learning_rate 3e-4
python3 train.py --exp_name lab2_run --resume logs/lab2_run/model_150.pt
```

`num_envs`, `max_iters`, `learning_rate` и `gripper_box` переопределяются аргументами командной строки. Полный конфиг запуска сохраняется в `logs/<имя_эксперимента>/config.json` вместе с числом сред, длиной эпизода и весами компонент награды.

## Где искать параметры

| Параметр | Где задан | Как изменить |
|---|---|---|
| `num_envs` | `train.py`, аргумент `--num_envs`; значение по умолчанию — `device_utils.py` | `--num_envs 2048` |
| `max_iters` | `train.py`, аргумент `--max_iters` | `--max_iters 500` |
| `learning_rate` | `mujoco_playground.config.manipulation_params.rsl_rl_config()` | `--learning_rate 3e-4` или `cfg["algorithm"]["learning_rate"]` в `config.py` |
| `gripper_box` | `mujoco_playground` — конфиг среды PandaPickCube | `--gripper_box 8.0` или `env_cfg.reward_config.scales.gripper_box` в `train.py` |

## Структура

- `config.py` — сборка конфига политики и PPO;
- `train.py` — обучение, переопределение параметров и сохранение конфига запуска;
- `inference.py` — запуск обученной политики и запись видео;
- `device_utils.py` — выбор CUDA/MPS/CPU и числа сред по умолчанию;
- `train.ipynb` — автономный вариант обучения в Google Colab;
- `logs/` — конфиги запусков, чекпоинты и видео.

## Отчёт

Текст лабораторной работы: `lab2_report.docx`.
