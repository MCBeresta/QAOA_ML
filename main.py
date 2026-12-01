import torch
import numpy as np
from QAOA import QAOA
import pandas as pd
from model import Qvant
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
import torch.nn as nn
import matplotlib.pyplot as plt
if __name__ == "__main__":
    J = np.load("J.npy")
    h = np.load("h_train.npy")
    h = torch.as_tensor(h, dtype=torch.float32)
    h=h[286:]
    qaoa = QAOA(torch.tensor(J, dtype=torch.float32))
    # data= pd.read_csv("submission.csv")
    angles = np.load("qaoa_targets.npz")
    angles = torch.tensor(
                angles["best_angles"][286:])
    # best_P=[]
    # best_loss=0
    # h_i = h[8].float().unsqueeze(0)
    #
    # best_p = 0.0
    # best_gamma = None
    # best_beta = None
    #
    # for i in range(100000):
    #
    #     gamma = torch.rand(1, 5) * 2 * np.pi
    #     beta = torch.rand(1, 5) * np.pi
    #
    #     with torch.no_grad():
    #         p = qaoa.p_ground(h_i, gamma, beta).item()
    #
    #     if p > best_p:
    #         best_p = p
    #         best_gamma = gamma.clone()
    #         best_beta = beta.clone()
    #
    #     if i % 10000 == 0:
    #         print(i, best_p)
    #
    # print("BEST RANDOM P:", best_p)

    ### ОБЯЗАТЕЛЬНО НАХУЙ ВСЕ В ТЕНЗОРА ПЕРЕВоДИТЬ
    h_train,h_val,angles_train,angles_val=train_test_split(h,angles,test_size=0.2,
    random_state=42)
    model = Qvant()
    losses={"mae_val":[],
            "mae_train":[],
            "p_down":[]}
    epochs = 250
    best_valid_Prob = 0
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.03)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3)
    model.train()
    for i in range(epochs):
        model.train()
        optimizer.zero_grad()



        pred = model(h_train)

        gamma = pred[:, :5]
        beta = pred[:, 5:]
        loss = criterion(pred,angles_train)

        loss.backward()
        optimizer.step()
        pred_val=model(h_val)
        mae_val=criterion(pred_val,angles_val).mean()
        gamma = pred_val[:, :5]
        beta = pred_val[:, 5:]
        prob_ground = qaoa.p_ground(h_val,gamma,beta).mean().item()
        scheduler.step(mae_val)
        print(f"epoch{i} \n MAE_train = {loss.mean().item()}")
        print(f"MAE_VAL={mae_val.mean().item()}")
        print(f"P_GROUN={prob_ground}")
        losses["mae_val"].append(mae_val.mean().item())
        losses["mae_train"].append(loss.mean().item())
        losses["p_down"].append(prob_ground)
        if prob_ground > best_valid_Prob :
            best_valid_Prob = prob_ground
            torch.save(model.state_dict(), 'best_model_weights.pth')
            print(f"*** Сохранены новые лучшие веса! (Probs: {prob_ground:.4f}) ***")
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    axes[0].plot(np.arange(epochs),losses["mae_val"],label = "validation")
    axes[0].plot(np.arange(epochs),losses["mae_train"],label = "train")
    axes[0].set_title("MAE_ERROR")
    axes[0].legend()
    axes[0].grid()

    axes[1].plot(np.arange(epochs),losses["p_down"],label = "p_down")
    axes[1].set_title("P_Down")
    axes[1].legend()
    axes[1].grid()
    plt.tight_layout()
    plt.show()
    ######### ТЕПЕРЬ ОБУЧИМ НЕПОСРЕДСТВЕННО НА МЕТРИКЕ СОРЕВНОВАНИЯ##########
    print("функция ошибки соревная")
    losses_prob_down={
            "p_down_train":[],
            "p_down_val":[]}
    model = Qvant()
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3)
    for i in range(epochs):
        model.train()
        optimizer.zero_grad()

        pred = model(h_train)

        gamma = pred[:, :5]
        beta = pred[:, 5:]

        loss =-qaoa.p_ground(h_train,gamma,beta).mean()

        loss.backward()
        optimizer.step()
        pred_val=model(h_val)
        gamma = pred_val[:, :5]
        beta = pred_val[:, 5:]
        loss_val = qaoa.p_ground(h_val,gamma,beta).mean()
        scheduler.step(loss_val)

        if loss_val.item() >best_valid_Prob :
            best_valid_Prob = loss_val.item()
            torch.save(model.state_dict(), 'best_model_weights.pth')
            print(f"*** Сохранены новые лучшие веса! (Probs: {loss_val.item():.4f}) ***")


        print(f"epoch{i} ")
        print(f"P_Down_TRAIN={loss.mean().item()}")
        print(f"P_Down_VAL={loss_val}")
        losses_prob_down["p_down_val"].append(loss_val.mean().item())
        losses_prob_down["p_down_train"].append(loss.mean().item())
    print(f"Train:{np.array(losses_prob_down["p_down_train"]).max}")
    print(f"Val:{np.array(losses_prob_down["p_down_val"]).max}")
    # fig, axes = plt.subplots(3, 1, figsize=(8, 6))
    # axes[0].plot(np.arange(epochs),losses["mae_val"],label = "validation")
    # axes[0].plot(np.arange(epochs),losses["mae_train"],label = "train")
    # axes[0].set_title("MAE_ERROR")
    # axes[0].legend()
    # axes[0].grid()
    #
    # axes[1].plot(np.arange(epochs),losses["p_down"],label = "p_down")
    # axes[1].set_title("P_Down_loss_func_mae")
    # axes[1].legend()
    # axes[1].grid()
    #
    # axes[2].plot(np.arange(epochs),losses_prob_down["p_down_train"],label = "p_down_train")
    # axes[2].plot(np.arange(epochs),losses_prob_down["p_down_val"],label = "p_down_val")
    # axes[2].set_title("P_Down_loss_func_p_down")
    # axes[2].legend()
    # axes[2].grid()
    # plt.tight_layout()
    # plt.show()


