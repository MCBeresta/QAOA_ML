import torch
import numpy as np
from QAOA import QAOA
import pandas as pd
from model import Qvant
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
import torch.nn as nn
import matplotlib.pyplot as plt
if 1 == 1:
    for lr in [ 1e-4, 3e-5]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        J = np.load("J.npy")

        h = np.load("h_train.npy")
        h = torch.as_tensor(h, dtype=torch.float32)
        qaoa = QAOA(
            torch.tensor(J, dtype=torch.float32),
            device=device
        )
        data = pd.read_csv("submission.csv")
        angles = torch.tensor(
            data.drop(columns=["id"]).values,
            dtype=torch.float32)

        model = Qvant()
        params = torch.load("best_model_weights.pth", weights_only=True)
        model.load_state_dict(params)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr
        )

        h_train, h_val, angles_train, angles_val = train_test_split(h, angles, test_size=0.2,
                                                                    random_state=42)

        losses = {"mae_val": [],
                  "mae_train": [],
                  "p_down": []}
        epochs = 350
        best_valid_Prob = 0

        print("функция ошибки соревная")
        losses_prob_down={
                "p_down_train":[],
                "p_down_val":[]}
        model = Qvant()
        model.load_state_dict(params)
        optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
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
        print(f"lr = { lr}")
        print(f"Train:{np.array(losses_prob_down["p_down_train"]).max}")
        print(f"Val:{np.array(losses_prob_down["p_down_val"]).max}")