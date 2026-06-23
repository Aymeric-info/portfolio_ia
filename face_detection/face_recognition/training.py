import torch.optim as optim
from model import Network
import torch.nn as nn

def train_model(dataloader, epochs=10):
    model = Network()
    criterion = nn.TripletMarginLoss()
    optimizer = optim.Adam(model.parameters())

    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0

        for batch_idx, (anchor, positive, negative) in enumerate(dataloader):
            emb_a = model.forward(anchor)
            emb_p = model.forward(positive)
            emb_n = model.forward(negative)

            loss = criterion(emb_a, emb_p, emb_n)

            optimizer.zero_grad()
            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()
        
        print(f'Epoch : {epoch},\nLoss : {epoch_loss/len(dataloader)}')