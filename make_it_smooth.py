import torch
import numpy as np
from QAOA import QAOA
import pandas as pd
from model import Qvant,QvantOptimizer
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
import torch.nn as nn
import matplotlib.pyplot as plt
###################ПОДГРУЗКА ДАННЫХ################################
if 1 == 1:
    J = np.load("J.npy")
    h = np.load("h_train.npy")
    h = torch.as_tensor(h, dtype=torch.float32)
    h_test = np.load("h_test.npy")
    h_test = torch.as_tensor(h_test,dtype=torch.float32)
    qaoa = QAOA(torch.tensor(J, dtype=torch.float32))
    angles = np.load("qaoa_targets.npz")
    angles = torch.tensor(
                angles["best_angles"][286:])


####################ПОДГОТОВКА ДАТАСЕТОВ И МОДЕЛИ ##########################
    h_train, h_val, angles_train, angles_val = train_test_split(h, angles, test_size=0.2,
                                                                random_state=42)
#     model = Qvant()
#     losses = {"mae_val": [],
#               "mae_train": [],
#               "p_down": []}
#     epochs = 250
#     best_valid_Prob = 0
#     criterion = nn.L1Loss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer,
#         mode="min",
#         factor=0.5,
#         patience=3)
#     model.train()
# ####################ОБУЧЕНИЕ НА MAE ##########################
#     for i in range(epochs):
#         model.train()
#         optimizer.zero_grad()
#
#         pred = model(h_train)
#
#         gamma = pred[:, :5]
#         beta = pred[:, 5:]
#         loss = criterion(pred, angles_train)
#
#         loss.backward()
#         optimizer.step()
#         pred_val = model(h_val)
#         mae_val = criterion(pred_val, angles_val).mean()
#         gamma = pred_val[:, :5]
#         beta = pred_val[:, 5:]
#         prob_ground = qaoa.p_ground(h_val, gamma, beta).mean().item()
#         scheduler.step(mae_val)
#         print(f"epoch{i} \n MAE_train = {loss.mean().item()}")
#         print(f"MAE_VAL={mae_val.mean().item()}")
#         print(f"P_GROUN={prob_ground}")
#         losses["mae_val"].append(mae_val.mean().item())
#         losses["mae_train"].append(loss.mean().item())
#         losses["p_down"].append(prob_ground)
#         if prob_ground > best_valid_Prob:
#             best_valid_Prob = prob_ground
#             torch.save(model.state_dict(), 'best_model_weights.pth')
#             print(f"*** Сохранены новые лучшие веса! (Probs: {prob_ground:.4f}) ***")
# ####################ОБУЧЕНИЕ НА p_down ##########################
#     print("функция ошибки соревная")
#     losses_prob_down={
#             "p_down_train":[],
#             "p_down_val":[]}
#     optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)
#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer,
#         mode="max",
#         factor=0.5,
#         patience=3)
#     for i in range(epochs):
#         model.train()
#         optimizer.zero_grad()
#
#         pred = model(h_train)
#
#         gamma = pred[:, :5]
#         beta = pred[:, 5:]
#
#         loss =-qaoa.p_ground(h_train,gamma,beta).mean()
#
#         loss.backward()
#         optimizer.step()
#         pred_val=model(h_val)
#         gamma = pred_val[:, :5]
#         beta = pred_val[:, 5:]
#         loss_val = qaoa.p_ground(h_val,gamma,beta).mean()
#         scheduler.step(loss_val)
#
#         if loss_val.item() >best_valid_Prob :
#             best_valid_Prob = loss_val.item()
#             torch.save(model.state_dict(), 'best_model_weights.pth')
#             print(f"*** Сохранены новые лучшие веса! (Probs: {loss_val.item():.4f}) ***")
#
#
#         print(f"epoch{i} ")
#         print(f"P_Down_TRAIN={loss.mean().item()}")
#         print(f"P_Down_VAL={loss_val}")
#########ДООУБУЧЕМ АККУРАТНО углы###########
    model = Qvant()
    h_t = torch.tensor(h, dtype=torch.float32)
    params = torch.load('best_model_weights.pth')
    model.load_state_dict(params)
    model.eval()

    with torch.no_grad():
        pred_angles = model(h_t)

    epochs = 400
    best_P_down = 0
    model_new=QvantOptimizer()
    optimizer_new = torch.optim.Adam(model_new.parameters(),lr=2e-2)
    parameters = torch.load('best_model_optim_weights.pth')
    model_new.load_state_dict(parameters)
    X = torch.tensor(np.concatenate([h_t,pred_angles],axis=1))

    scheduler_new=torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_new,
        mode="min",
        factor=0.5,
        patience=3)
    model_new.train()
    for i in range(100):
        print(f"epoch {i}")
        optimizer_new.zero_grad()
        deltas = 0.1 * torch.tanh(model_new(X))
        new_angles = deltas + pred_angles
        new_gamma=new_angles[:,:5]
        new_beta = new_angles[:, 5:]
        loss = -qaoa.p_ground(h, new_gamma, new_beta).mean()
        loss.backward()
        optimizer_new.step()
        scheduler_new.step(loss.item())
        if -1*loss.item() > best_P_down:
            best_P_down =  -1*loss.item()
            torch.save(model_new.state_dict(), 'best_model_optim_weights.pth')
            print(f"*** Сохранены новые лучшие веса! (Probs: {-1*loss.item():.4f}) ***")

    model_new_2 = QvantOptimizer()
    optimizer_new = torch.optim.Adam(model_new_2.parameters(),lr=2e-2)
    scheduler_new=torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_new,
        mode="min",
        factor=0.5,
        patience=3)
    with torch.no_grad():
        deltas_1 = model_new(X)

    pred_2_angles = pred_angles + 0.1 * torch.tanh(deltas_1)
    for i in range(50):
        print(f"epoch {i}")
        optimizer_new.zero_grad()
        deltas = 0.1 * torch.tanh(model_new_2(X))
        new_angles = deltas + pred_2_angles
        new_gamma=new_angles[:,:5]
        new_beta = new_angles[:, 5:]
        loss = -qaoa.p_ground(h, new_gamma, new_beta).mean()
        loss.backward()
        optimizer_new.step()
        scheduler_new.step(loss.item())
        if -1*loss.item() > best_P_down:
            best_P_down =  -1*loss.item()
            torch.save(model_new_2.state_dict(), 'best_model_optim_weights_2.pth')
            print(f"*** Сохранены новые лучшие веса! (Probs: {-1*loss.item():.4f}) ***")


    ################НАКОНЕЦ ПРЕДСКАЖЕМ##########################model.eval()
model_new.eval()
model_new_2.eval()

h_test_t = torch.tensor(h_test, dtype=torch.float32)


with torch.no_grad():
    angles_test = model(h_test_t)


X_test_1 = torch.cat([h_test_t, angles_test], dim=1)

with torch.no_grad():
    delta_1 = 0.1 * torch.tanh(model_new(X_test_1))

angles_1 = angles_test + delta_1


X_test_2 = torch.cat([h_test_t, angles_1], dim=1)

with torch.no_grad():
    delta_2 = 0.1 * torch.tanh(model_new_2(X_test_2))

angles_final = angles_1 + delta_2


gamma = angles_final[:, :5]
beta = angles_final[:, 5:]


submission = pd.DataFrame({
    "id": np.arange(len(h_test))
})

for i in range(5):
    submission[f"gamma_{i}"] = gamma[:, i].numpy()

for i in range(5):
    submission[f"beta_{i}"] = beta[:, i].numpy()

submission.to_csv("submission(1).csv", index=False)

print(submission.head())
print(submission.shape)