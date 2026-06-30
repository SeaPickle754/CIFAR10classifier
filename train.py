import dataset
import random
import time
import model
from torch.utils.data import DataLoader
import struct
import torchvision.transforms as transforms
import numpy as np
import torch
import torch.nn as nn
import dataset
import os
# various abstracted functions
import util
import argparse


# create the CUDA device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using: ", device)

DATASET = "uoft-cs/cifar10"
MODEL_NAME = "communal2"
# this is fixed for now as learning_rates only has 3 members
# TODO: fix this
NUM_MODELS = 3
epochs = 20
EXTRA_VALIDATION = False
#parse command line options to set variables
parser = argparse.ArgumentParser()

parser.add_argument('-e', '--epochs', type=int, default=epochs, help="number of training epoches")
parser.add_argument('-d', '--dataset', type=str, default=DATASET, help="path to Hugging Face dataset to train on")
parser.add_argument('output', help="file path to output trained models and data to", type = str, default = MODEL_NAME)
parser.add_argument('-V', '--extraValidation', help="extra validation steps. Longer runtime but more data.", action='store_true')
args = parser.parse_args()
epochs = args.epochs
DATASET = args.dataset
MODEL_NAME = args.output
EXTRA_VALIDATION = args.extraValidation
print(f"Training model {MODEL_NAME} on {DATASET} with {epochs} epochs")
#if the output dir doesnt exist we make it
os.makedirs(MODEL_NAME, exist_ok=True)


print("loading train dataset...")
train_transform = transforms.Compose([
transforms.RandomCrop(32, padding=2),
transforms.RandomHorizontalFlip(),
transforms.RandomRotation(5),
transforms.ToTensor(),
transforms.Normalize(
    (0.4914, 0.4822, 0.4465),
    (0.2470, 0.2435, 0.2616)
)
])
train_dataset = dataset.HFDataset(
    DATASET,
    split="train",
    image_column="img",
    label_column="fine_label",
    transform=train_transform
)
print("Done.")
train_size = len(train_dataset)
print(f"Training Dataset Size: {train_size}")

print("Loading test dataset...", end="")
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])
test_dataset = dataset.HFDataset(
    DATASET,
    split="test",
    image_column="img",
    label_column="fine_label",
    transform=test_transform,
)
print("Done.\n")


categories = set(train_dataset.dataset["fine_label"])
print(f"Detected {len(categories)} Categories.\n")

# i think largely unnesasary
# due to large size of datasets it can slow down running quite
# a lot. Skipping.
print("Checking for NULL dataset fields...", end = "")
for i in range(0):#(len(train_dataset)):
    image, label = train_dataset[i]

    if image is None:
        print(f"Image is None at index {i}")
        break

    if label is None:
        print(f"Label is None at index {i}")
        break
print("SKIPPED")

print("Loading Datasets...", end="")
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
print("Done!")
print("Creating Model...")

# add a higher penalty for misclassifing some items
loss_fn = nn.CrossEntropyLoss()

# use varying learning rates
learning_rates = [random.randint(90, 110)/1000 for i in range(0, NUM_MODELS)]

# create the optimizer array for each model
random.seed(time.time())
training_accuracy = []
test_accuracy = []
models = []
optimizers = []
schedulers = []
bestModel = []
for seed in range(NUM_MODELS):
    torch.manual_seed(random.randint(0, 2**31))
    models.append(model.SimpleNN().to(device))
    
    optimizers.append(torch.optim.SGD(models[seed].parameters(), lr=learning_rates[seed], momentum = 0.9, weight_decay=5e-4))
    schedulers.append(torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[-1], T_max=epochs))

for epoch in range(epochs):
    print(f"Starting Epoch: {epoch+1}/{epochs}\n\n\n")
    for i in models:
        i.train()
    total_loss = 0
    minLoss = 10
    startTime = time.time()
    # loop through dataset
    for images, labels in train_loader:
        
        #send to CUDA cores for faster training
        images=images.to(device)
        labels=labels.to(device)
        for index, model_ in enumerate(models):

            outputs = model_(images)
            loss = loss_fn(outputs, labels)

            optimizers[index].zero_grad()
            loss.backward()
            optimizers[index].step()

            total_loss += loss.item()
            if loss.item() < minLoss:
                minLoss = loss.item()
    # model has finished training on dataset.
    # give some stats and start evaluating the model.
    endTime = time.time()
    timeTaken = endTime-startTime
    timeRemaining = timeTaken*(epochs-epoch)
    print(f"Epoch {epoch+1}/{epochs} Finished, Loss: {total_loss:.4f}") 
    print(f"Min. Per item loss: {round(minLoss,4)}")
    print(f"Average Per Item Loss: {round((total_loss)/len(train_dataset), 6)}")
    print(f"Time Elapsed: {round(timeTaken,2)} seconds.")
    print(f"Approx. Time Remaining Estimate: {int(timeRemaining/60)}m {int(timeRemaining%60)}s\n")
          # step the scedulers
    for scheduler in schedulers: 
        scheduler.step()
    # find which model is the best so we know which one to give more
    # weight to in the ensemble
    accuracies = []
    # validate each model individually so we if the committee is helping
    for i in range(0, len(models)):
        accuracy = util.validateModel(models[i], test_loader, device)
        print(f"model{i} accuracy: {accuracy*100}")
        accuracies.append(accuracy)

    print(f"\nEvaluating Commitee against test Dataset...")
    # check the validation accuracy of the model on the current epoch
    # against the test dataset
    bestModel.append(accuracies.index(max(accuracies)))
    test_accuracy.append(util.validateModels(models, test_loader, device, accuracies.index(max(accuracies))))

    # only if we want the extra data do we test it against the training dataset. 
    if EXTRA_VALIDATION:
        print("Evaluating Committee against training dataset...")
        training_accuracy.append(util.validateModels(models, train_loader, device, accuracies.index(max(accuracies))))
   # finished epoches: Save models and validate
util.saveCommittee(models, MODEL_NAME)
accuracies = []

# evaluate models indivudually to ensure the commitee is helping
#for i in range(0, len(models)):
#    accuracy = util.validateModel(models[i], test_loader, device)
#    print(f"model{i} accuracy: {accuracy*100}")
#    accuracies.append(accuracy)
print(f"{util.validateModels(models, test_loader, device, accuracies.index(max(accuracies)))*100}% accuracy overall")

if EXTRA_VALIDATION:
    print(f"W/o access to test set: {util.validateModels(models,test_loader,device,max(set(bestModel),key=bestModel.count))*100}%")
util.saveTrainingData(MODEL_NAME, training_accuracy, test_accuracy)
