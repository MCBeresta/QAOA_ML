import numpy as np
import torch
import os
from QAOA import QAOA


# ============================================================
# НАСТРОЙКИ
# ============================================================

N_STARTS = 30          # сколько случайных стартов для каждого h
MAX_STEPS = 1000       # максимум итераций одного старта
PATIENCE = 20         # остановка после 30 итераций без улучшения
MIN_DELTA = 3e-4      # считаем улучшением только если P вырос хотя бы на это
LR = 0.03             # learning rate Adam

SEED = 42

# Файлы
RESULT_FILE = "qaoa_targets.npz"
CHECKPOINT_FILE = "qaoa_checkpoint.npz"


# ============================================================
# SEED
# ============================================================

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# ЗАГРУЗКА ДАННЫХ
# ============================================================
J = np.load("J.npy")
h = np.load("h_train.npy")

# Загружаем checkpoint
checkpoint = np.load("qaoa_checkpoint.npz")

best_angles = checkpoint["best_angles"]
best_P = checkpoint["best_P"]
best_steps = checkpoint["best_steps"]

# Находим последний уже посчитанный h
done = np.where(best_P > 0)[0]

if len(done) == 0:
    start_idx = 0
else:
    start_idx = done[-1] + 1

print("Уже посчитано:", start_idx)
print("Продолжаем с:", start_idx)

print("J shape:", J.shape)
print("h shape:", h.shape)


# ============================================================
# QAOA
# ============================================================

qaoa = QAOA(
    torch.tensor(J, dtype=torch.float32)
)


# ============================================================
# МАССИВЫ ДЛЯ РЕЗУЛЬТАТОВ
#
# best_angles:
#   gamma_0 ... gamma_4 beta_0 ... beta_4
#
# shape = (500, 10)
#
# best_P:
#   лучший P_ground для каждого h
#
# shape = (500,)
# ============================================================

best_angles = np.zeros((len(h), 10), dtype=np.float32)
best_P = np.zeros(len(h), dtype=np.float32)

# Сколько итераций использовал лучший старт для каждого h
best_steps = np.zeros(len(h), dtype=np.int32)


# ============================================================
# ОСНОВНОЙ ЦИКЛ
# ============================================================

for h_idx in range(start_idx, len(h)):

    print("\n" + "=" * 70)
    print(f"h {h_idx + 1}/{len(h)}")
    print("=" * 70)

    # --------------------------------------------------------
    # Один h -> shape (1, 12)
    # --------------------------------------------------------

    h_i = torch.tensor(
        h[h_idx],
        dtype=torch.float32
    ).unsqueeze(0)

    # Лучший результат для этого h
    best_p_for_h = -1.0
    best_gamma_for_h = None
    best_beta_for_h = None
    best_steps_for_h = 0

    # --------------------------------------------------------
    # 30 случайных стартов
    # --------------------------------------------------------

    for start in range(N_STARTS):

        # ----------------------------------------------------
        # Случайные начальные углы
        # ----------------------------------------------------

        gamma = torch.rand(
            1,
            qaoa.p,
            dtype=torch.float32,
            requires_grad=True
        )

        beta = torch.rand(
            1,
            qaoa.p,
            dtype=torch.float32,
            requires_grad=True
        )

        optimizer = torch.optim.Adam(
            [gamma, beta],
            lr=LR
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        best_p_start = -1.0
        no_improve = 0
        steps_used = MAX_STEPS

        for step in range(MAX_STEPS):

            optimizer.zero_grad()

            p_ground = qaoa.p_ground(
                h_i,
                gamma,
                beta
            ).mean()

            loss = -p_ground

            loss.backward()
            optimizer.step()

            # P после текущего шага
            current_p = p_ground.item()

            # -----------------------------------------------
            # Проверяем улучшение
            # -----------------------------------------------

            if current_p > best_p_start + MIN_DELTA:

                best_p_start = current_p
                no_improve = 0

            else:

                no_improve += 1

            # -----------------------------------------------
            # Early stopping
            # -----------------------------------------------

            if no_improve >= PATIENCE:

                steps_used = step + 1
                break

        # ----------------------------------------------------
        # Если этот старт оказался лучшим
        # ----------------------------------------------------

        if best_p_start > best_p_for_h:

            best_p_for_h = best_p_start

            best_gamma_for_h = gamma.detach().clone()
            best_beta_for_h = beta.detach().clone()

            best_steps_for_h = steps_used

        print(
            f"start {start + 1:2d}/{N_STARTS} | "
            f"P = {best_p_start:.6f} | "
            f"steps = {steps_used}"
        )

    # ========================================================
    # СОХРАНЯЕМ ЛУЧШИЙ РЕЗУЛЬТАТ ДЛЯ ЭТОГО h
    # ========================================================

    best_P[h_idx] = best_p_for_h

    best_angles[h_idx] = torch.cat(
        [
            best_gamma_for_h,
            best_beta_for_h
        ],
        dim=1
    ).cpu().numpy()[0]

    best_steps[h_idx] = best_steps_for_h

    print("\nBEST:")
    print(f"P = {best_p_for_h:.8f}")
    print(f"steps = {best_steps_for_h}")

    # ========================================================
    # CHECKPOINT ПОСЛЕ КАЖДОГО h
    #
    # Если ночью Python/компьютер упадёт,
    # результаты уже посчитанных h останутся.
    # ========================================================

    np.savez(
        CHECKPOINT_FILE,
        best_angles=best_angles,
        best_P=best_P,
        best_steps=best_steps
    )

    print(f"Checkpoint сохранён: {CHECKPOINT_FILE}")


# ============================================================
# ФИНАЛЬНОЕ СОХРАНЕНИЕ
# ============================================================

np.savez(
    RESULT_FILE,
    best_angles=best_angles,
    best_P=best_P,
    best_steps=best_steps
)


# ============================================================
# СТАТИСТИКА
# ============================================================

print("\n")
print("=" * 70)
print("ГОТОВО")
print("=" * 70)

print("angles shape:", best_angles.shape)
print("P shape:", best_P.shape)

print("P mean   :", best_P.mean())
print("P std    :", best_P.std())
print("P median :", np.median(best_P))
print("P min    :", best_P.min())
print("P max    :", best_P.max())

print("P > 0.25 :", np.mean(best_P > 0.25))
print("P > 0.50 :", np.mean(best_P > 0.50))
print("P > 0.70 :", np.mean(best_P > 0.70))
print("P > 0.80 :", np.mean(best_P > 0.80))

print("mean best steps   :", best_steps.mean())
print("median best steps :", np.median(best_steps))

print("\nРезультат сохранён в:")
print(RESULT_FILE)


# ============================================================
# ВЫКЛЮЧЕНИЕ КОМПЬЮТЕРА
# ============================================================

print("\nВсе 500 h обработаны.")
print("Компьютер выключится через 60 секунд.")

os.system("shutdown /s /t 60")