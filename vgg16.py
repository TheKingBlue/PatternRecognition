import os

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image

NUM_EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.001

class PlantDataset(Dataset):
    def __init__(self, dataframe, class_to_idx, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        image_path = self.dataframe.loc[idx, "image_path"]
        species = self.dataframe.loc[idx, "species"]

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Convert species to numerical label
        label = self.class_to_idx[species]

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        return image, label


class VGG16(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU())
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(), 
            nn.MaxPool2d(kernel_size = 2, stride = 2))
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU())
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2))
        self.layer5 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU())
        self.layer6 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU())
        self.layer7 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2))
        self.layer8 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU())
        self.layer9 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU())
        self.layer10 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2))
        self.layer11 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU())
        self.layer12 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU())
        self.layer13 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2))
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(7*7*512, 4096),
            nn.ReLU())
        self.fc1 = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU())
        self.fc2= nn.Sequential(
            nn.Linear(4096, num_classes))
    
    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        out = self.layer7(out)
        out = self.layer8(out)
        out = self.layer9(out)
        out = self.layer10(out)
        out = self.layer11(out)
        out = self.layer12(out)
        out = self.layer13(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        out = self.fc1(out)
        out = self.fc2(out)
        return out
    

def data_loader(df, batch_size, class_to_idx, transform):
    train_df = df[df["split"] == "train"]
    valid_df = df[df["split"] == "valid"]
    test_df = df[df["split"] == "test"]

    # Create datasets
    train_dataset = PlantDataset(train_df, class_to_idx, transform=transform)
    valid_dataset = PlantDataset(valid_df, class_to_idx, transform=transform)
    test_dataset = PlantDataset(test_df, class_to_idx, transform=transform)

    # Create dataloaders
    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True,num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, valid_loader, test_loader

def remove_0train(df):
    split_counts = df.groupby(["species", "split"]).size().unstack(fill_value=0)

    removed_species = split_counts[split_counts["train"] == 0]
    print(f"Species removed: {len(removed_species)} - {list(removed_species.index)}")

    df.drop(df[df["species"].isin(removed_species.index)].index)

    return df

def setup_df():
    data = []

    for split in ["test", "train", "valid"]:
        split_path = os.path.join("data/plant_data", split)

        for species in os.listdir(split_path):
            species_path = os.path.join(split_path, species)

            for image in os.listdir(species_path):
                image_path = os.path.join(species_path, image)

                data.append({
                    "image_path": image_path,
                    "species": species,
                    "split": split
                })

    df = remove_0train(pd.DataFrame(data))
    return df

def trainVGG16(device, num_classes, train_loader, valid_loader, class_names):
    total_steps = len(train_loader)

    weight_decay = 0.005
    momentum = 0.9
    model = VGG16(num_classes).to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay, momentum=momentum)

    output_folder = "misclassified"
    os.makedirs(output_folder, exist_ok=True)

    for epoch in range(NUM_EPOCHS):
        model.train()

        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Step [{i+1}/{total_steps}], Loss: {loss.item():.4f}')

        # Validation
        model.eval()

        misclassified = []

        with torch.no_grad():
            correct = 0
            total = 0

            for images, labels in valid_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                # Save misclassified images in final epoch
                if epoch == NUM_EPOCHS - 1:

                    wrong_indices = (predicted != labels).nonzero(as_tuple=True)[0]

                    for idx in wrong_indices:

                        actual_idx = labels[idx].item()
                        predicted_idx = predicted[idx].item()

                        actual_species = class_names[actual_idx]
                        predicted_species = class_names[predicted_idx]

                        filename = (f"actual_{actual_species}_predicted_{predicted_species}_{len(misclassified)}.png")
                        filepath = os.path.join(output_folder, filename)

                        # Save image
                        save_image(images[idx].cpu(), filepath)

                        misclassified += [filename]

                del images, labels, outputs

            print(f'Accuracy of the network on the {total} validation images: {(100 * correct / total):.2f} %')

def main():
    df = setup_df()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    species = sorted(df["species"].unique())
    class_to_idx = {name: idx for idx, name in enumerate(species)}
    num_classes = len(species)
    print(f'Number of classes: {num_classes}')
    print(class_to_idx)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using: {device}')

    train_loader, valid_loader, _ = data_loader(df, BATCH_SIZE, class_to_idx, transform)
    trainVGG16(device, num_classes, train_loader, valid_loader, species)
    

if __name__ == '__main__':
    main()