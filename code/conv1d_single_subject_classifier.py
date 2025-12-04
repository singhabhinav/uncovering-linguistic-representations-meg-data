import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import utils
import matplotlib.pyplot as plt
import csv
import os
import random
import shutil
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from collections import defaultdict


class Conv1DNet(nn.Module):
    def __init__(self, num_classes, dropout_probability=0.3):
        super(Conv1DNet, self).__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(32, num_classes, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_probability)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.conv2(x)
        x = self.relu(x)
        x = self.dropout(x)

        """
        x = self.conv3(x)
        x = self.relu(x)
        x = self.dropout(x)
        """
        
        x = self.conv4(x)
        x = self.adaptive_pool(x)
        return x.squeeze(2)


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.best_loss = float('inf')
        self.counter = 0
        self.min_delta = min_delta

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


class MEGDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.data[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )

    def get_labels(self):
        return self.labels


def train_model(model,
                train_loader,
                criterion,
                optimizer,
                device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for data, labels in train_loader:
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    train_loss = running_loss / len(train_loader)
    train_acc = correct / total
    f1 = f1_score(all_labels, all_preds, average='weighted')
    return train_loss, train_acc, f1


def evaluate_model(model,
                   val_loader,
                   criterion,
                   device,
                   display_cm=False,
                   class_names=None,
                   cm_file_name=None,
                   cm_plot_title=None):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, labels in val_loader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss = running_loss / len(val_loader)
    val_acc = correct / total
    f1 = f1_score(all_labels, all_preds, average='weighted')

    if display_cm:
        os.makedirs(os.path.dirname(cm_file_name), exist_ok=True)
        cm = confusion_matrix(all_labels, all_preds)
        cm_percent = cm.astype('float') / cm.sum(axis=1, keepdims=True) * 100
        plt.figure(figsize=(8, 6))
        ax = sns.heatmap(
            cm_percent,
            vmin=0,
            vmax=100,
            annot=False,
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names
        )
        annotate_heatmap(cm, cm_percent)
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.set_label_position('top')
        ax.set_xlabel("Predicted Labels", fontsize=10)
        ax.set_ylabel("True Labels", fontsize=10)
        plt.title(cm_plot_title, fontsize=14)
        plt.tight_layout()
        plt.savefig(cm_file_name, dpi=300, bbox_inches='tight')
        plt.close()

    return val_loss, val_acc, f1

def annotate_heatmap(cm, cm_percent):
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j + 0.5, i + 0.5,
                     f"{cm[i, j]:.0f}\n({cm_percent[i, j]:.2f}%)",
                     ha="center", va="center", color="black")


def train_final_model(train_data,
                      train_labels,
                      num_epochs,
                      selected_channel,
                      device,
                      tensorboard_log_dir=None,
                      model_checkpoint_dir=None):
    X_train, X_val, y_train, y_val = train_test_split(
        train_data,
        train_labels,
        test_size=train_test_split_ratio,
        stratify=train_labels,
        random_state=SEED
    )

    train_dataset = MEGDataset(X_train, y_train)
    val_dataset = MEGDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    model = Conv1DNet(
        num_classes = len(word_types),
        dropout_probability=dropout_prob
    )
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4
    )
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.1, 
        patience=5, 
        min_lr=1e-6
    )

    best_val_loss = float('inf')
    best_model = None
    early_stopping = EarlyStopping(
        patience=early_stopping_patience, 
        min_delta=min_delta_early_stopping
    )
    writer_train = SummaryWriter(log_dir=f"{tensorboard_log_dir}/train")
    writer_val = SummaryWriter(log_dir=f"{tensorboard_log_dir}/val")

    writer_train.add_graph(
        model, 
        torch.randn(1, train_data.shape[1]).to(device)
    )

    writer_train.add_hparams(
        {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "train_test_split_ratio": train_test_split_ratio,
            "target_samples_per_class": target_samples_per_class,
            "dropout_probability": dropout_prob,
            "with_replacement": str(with_replacement).lower(),
            "selected_channel": selected_channel,
            "early_stopping_patience": early_stopping_patience,
        },
        {
            "dummy_metric": 0.0,
        }
    )

    for epoch in range(num_epochs):
        train_loss, train_acc, train_f1 = train_model(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )
        val_loss, val_acc, val_f1 = evaluate_model(
            model, 
            val_loader, 
            criterion, 
            device
        )
        writer_train.add_scalar('Loss', train_loss, epoch)
        writer_val.add_scalar('Loss', val_loss, epoch)
        writer_train.add_scalar('Accuracy', train_acc, epoch)
        writer_val.add_scalar('Accuracy', val_acc, epoch)
        writer_train.add_scalar('F1-Score', train_f1, epoch)
        writer_val.add_scalar('F1-Score', val_f1, epoch)
        
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, "
            f"Val Loss: {val_loss:.4f}, Train Acc: {train_acc:.4f}, "
            f"Val Acc: {val_acc:.4f}, Train F1: {train_f1:.4f}, "
            f"Val F1: {val_f1:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model.state_dict()

        if early_stopping(val_loss):
            print(f"Early stopping triggered at epoch {epoch}")
            break

    writer_train.close()
    writer_val.close()
    if best_model is not None:
        model.load_state_dict(best_model)
        if model_checkpoint_dir is not None:
            os.makedirs(model_checkpoint_dir, exist_ok=True)
            model_path = os.path.join(
                model_checkpoint_dir,
                "best_final_model.pth"
            )
            torch.save(model.state_dict(), model_path)
        print(f"Best model saved at {model_path}")
    return model


def training_process(subject_ids,
                     epochs,
                     number_of_epochs_for_averaging,
                     train_test_split_ratio,
                     with_replacement, 
                     target_samples_per_class,
                     selected_channel,
                     scaling_factor,
                     data_directory,
                     tensor_board_directory,
                     figs_directory,
                     logs_directory,
                     model_checkpoint_directory,
                     logfile,
                     normalization_stats_save_path):
    try:
        train_data, train_labels, test_data, test_labels = (
            utils.get_training_test_data(
                data_directory,
                train_test_split_ratio,
                word_types,
                selected_channel,
                subject_ids=[subject_ids],
                scaling_factor=scaling_factor,
                seed=SEED,
                number_of_epochs_for_averaging=number_of_epochs_for_averaging,
                with_replacement=with_replacement,
                target_samples_per_class=target_samples_per_class,
                figure_save_path=(
                    f"{figs_directory}/averaged_epochs/"
                ),
                normalization_stats_save_path=normalization_stats_save_path,
            )
        )
    except ValueError as e:
        print(f"ValueError occurred during data averaging: {e}")
        return


    train_data = train_data.reshape(
        train_data.shape[0],
        train_data.shape[2]
    )
    test_data = test_data.reshape(
        test_data.shape[0],
        test_data.shape[2]
    )

    skf = StratifiedKFold(
        n_splits=n_splits_cv,
        shuffle=True,
        random_state=SEED
    )
    results = defaultdict(list)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_data, train_labels)):
        print(f"Processing fold {fold_idx + 1}...")

        X_train, X_val = train_data[train_idx], train_data[val_idx]
        y_train, y_val = train_labels[train_idx], train_labels[val_idx]
        print(X_train.shape)
        print(X_val.shape)

        train_dataset = MEGDataset(X_train, y_train)
        val_dataset = MEGDataset(X_val, y_val)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        model = Conv1DNet(
            num_classes = len(word_types),
            dropout_probability=dropout_prob
        )
        model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.1,
            patience=5,
            min_lr=1e-6
        )
        early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=min_delta_early_stopping
        )
        tb_log_dir = (
            f"{tensor_board_directory}/avg_epochs_"
            f"{number_of_epochs_for_averaging}_fold_{fold_idx + 1}_with_replacement_"
            f"{str(with_replacement).lower()}"
        )
        writer_train = SummaryWriter(log_dir=f"{tb_log_dir}/train")
        writer_val = SummaryWriter(log_dir=f"{tb_log_dir}/val")

        best_val_acc = -np.inf
        best_val_f1 = -np.inf 
        lowest_val_loss = np.inf
        best_model_state = None
        for epoch in range(epochs):
            train_loss, train_acc, train_f1 = train_model(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )
            val_loss, val_acc, val_f1 = evaluate_model(
                model,
                val_loader,
                criterion,
                device
            )
            writer_train.add_scalar('Loss', train_loss, epoch)
            writer_val.add_scalar('Loss', val_loss, epoch)
            writer_train.add_scalar('Accuracy', train_acc, epoch)
            writer_val.add_scalar('Accuracy', val_acc, epoch)
            writer_train.add_scalar('F1-Score', train_f1, epoch)
            writer_val.add_scalar('F1-Score', val_f1, epoch)

            scheduler.step(val_loss)
            print(
                f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                f"Train Acc: {train_acc:.4f}%, Val Acc: {val_acc:.4f}%, "
                f"Train F1 Score: {train_f1:.4f}, Val F1 Score:{val_f1:.4f}"
            )

            if val_loss < lowest_val_loss:
                lowest_val_loss = val_loss
                best_model_state = model.state_dict()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
            if early_stopping(val_loss):
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break

        writer_train.close()
        writer_val.close()

        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        cm_file_name = (
            f"{figs_directory}/"
            f"confusion_matrix/averaging_epochs_"
            f"{number_of_epochs_for_averaging}_cv_fold_{fold_idx + 1}.png"
        )

        cm_plot_title = (
            f"Confusion Matrix: Subject ID - {str(subject_ids)}, Nr Avg Epochs - "
            f"{number_of_epochs_for_averaging}, Cross Validation Fold - {fold_idx + 1}"
        )

        """
        _, _, _ = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
            display_cm=True,
            class_names=word_types,
            cm_file_name=cm_file_name,
            cm_plot_title=cm_plot_title
        )
        """

        results['val_loss'].append(val_loss)
        results['val_acc'].append(best_val_acc)
        results['val_f1'].append(best_val_f1)

    print("\nCross-Validation Summary:")
    print(
        f"Validation Loss: Mean={np.mean(results['val_loss']):.4f}, "
        f"Std={np.std(results['val_loss']):.4f}"
    )
    print(
        f"Validation Accuracy: Mean={np.mean(results['val_acc']):.4f}%, "
        f"Std={np.std(results['val_acc']):.4f}%"
    )
    print(
        f"Validation F1 Score: Mean={np.mean(results['val_f1']):.4f}, "
        f"Std={np.std(results['val_f1']):.4f}"
    )

    utils.plot_cross_validation_results(
        results,
        f"{figs_directory}/"
        f"/f1score_accuracy/"
        f"subject_{str(subject_ids)}_averaging_epochs_{number_of_epochs_for_averaging}.png"
    )

    final_train_tb_log_dir = (
        f"{tensor_board_directory}/avg_epochs_"
        f"{number_of_epochs_for_averaging}_final_training_with_replacement_"
        f"{str(with_replacement).lower()}"
    )

    final_model_checkpoint_dir = (
        f"{model_checkpoint_directory}/avg_epochs_"
        f"{number_of_epochs_for_averaging}_final_training_with_replacement_"
        f"{str(with_replacement).lower()}"
    )

    final_model = train_final_model(
        train_data,
        train_labels,
        epochs,
        selected_channel,
        device,
        final_train_tb_log_dir,
        final_model_checkpoint_dir
    )

    test_dataset = MEGDataset(test_data, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=10, shuffle=False)

    cm_file_name = (
        f"{figs_directory}/"
        f"confusion_matrix/averaging_epochs_"
        f"{number_of_epochs_for_averaging}_test_data.png"
    )

    cm_plot_title = (
        f"Confusion Matrix: Subject ID - {str(subject_ids)}, Nr Avg Epochs - "
        f"{number_of_epochs_for_averaging}, Test Data"
    )

    test_loss, test_acc, test_f1_score = evaluate_model(
        final_model,
        test_loader,
        criterion,
        device,
        display_cm=True,
        class_names=word_types,
        cm_file_name=cm_file_name,
        cm_plot_title=cm_plot_title
    )

    with open(logfile, "a") as file:
        writer = csv.writer(file)
        writer.writerow([
            subject_ids,
            number_of_epochs_for_averaging,
            np.mean(results['val_acc']),
            np.mean(results['val_f1']),
            test_acc,
            test_f1_score
        ])

    final_test_tb_log_dir = (
        f"{tensor_board_directory}/avg_epochs_"
        f"{number_of_epochs_for_averaging}_final_test_with_replacement_"
        f"{str(with_replacement).lower()}"
    )

    writer_test = SummaryWriter(log_dir=f"{final_test_tb_log_dir}/test")
    writer_test.add_scalar('Test/Final_Loss', test_loss, global_step=1)
    writer_test.add_scalar('Test/Final_Accuracy', test_acc, global_step=1)
    writer_test.add_scalar('Test/Final_F1_Score', test_f1_score, global_step=1)
    writer_test.close()

    print(
        f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}%, "
        f"Test F1 Score: {test_f1_score:.4f}"
    )

# Setting SEEDS
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

# Neural Network Settings
train_test_split_ratio = 0.3
early_stopping_patience = 10
epochs = 500
batch_size = 256
learning_rate = 0.01
dropout_prob = 0.1
n_splits_cv = 3
min_delta_early_stopping = 0.0001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
architecture_type = f"conv1d_lr_{learning_rate}"

# Data Settings
target_samples_per_class = 20000
with_replacement = True
word_types = ["NOUN", "VERB", "ADJ", "PROPN"]
num_classes = len(word_types)
max_nr_epochs_to_average = 80

basedir = "/proj/ciptmp/un03ivoq/neuroscience_lab"
data_directory = f"{basedir}/data/reduced/"
subject_ids = [1,2,3,4,5,6,8,9,10,11,12,15,16,17,19,20,21,22,23,24,25,26,27,28,29,30,31,32]
selected_channels = ["A196", "A211", "A197", "A210", "A179", "A193"]
scaling_factor = 1 # Use 1e15 to covert to fT from T

def main():
    for channel_id in selected_channels:
        logs_directory = f"{basedir}/channel_analysis/{architecture_type}/channel_{channel_id}/logs"
        logfile = f"{logs_directory}/single_subject_with_replacement_{str(with_replacement).lower()}.csv"
        results_directory = f"{basedir}/channel_analysis/{architecture_type}/channel_{channel_id}/final_results"
        os.makedirs(os.path.dirname(logfile), exist_ok = True)

        for subject_id in subject_ids:
            for number_of_epochs_for_averaging in range(1, max_nr_epochs_to_average, 4):
                tensor_board_directory = f"{basedir}/channel_analysis/{architecture_type}/channel_{channel_id}/subject_{subject_id}/tensorboard_logs/"
                figs_directory = f"{basedir}/channel_analysis/{architecture_type}/channel_{channel_id}/subject_{subject_id}/figs"
                model_checkpoint_directory = f"{basedir}/channel_analysis/{architecture_type}/channel_{channel_id}/subject_{subject_id}/model_checkpoint"
                normalization_stats_save_path = f"{basedir}/channel_analysis/{architecture_type}/channel_{channel_id}/subject_{subject_id}/normalization_stats"
                normalization_stats_save_path = (
                    f"{normalization_stats_save_path}/avg_epochs_"
                    f"{number_of_epochs_for_averaging}_final_training_with_replacement_"
                    f"{str(with_replacement).lower()}/train_data_stats.pt"
                )
                print(
                    f"Starting training for subject id - {subject_id}, channel_id - {channel_id} and epochs for "
                    f"averaging - {number_of_epochs_for_averaging}, with replacement - "
                    f"{with_replacement}"
                )
                training_process(
                    subject_id,
                    epochs,
                    number_of_epochs_for_averaging,
                    train_test_split_ratio,
                    with_replacement,
                    target_samples_per_class,
                    channel_id,
                    scaling_factor,
                    data_directory,
                    tensor_board_directory,
                    figs_directory,
                    logs_directory,
                    model_checkpoint_directory,
                    logfile,
                    normalization_stats_save_path
                )
        utils.save_subjectwise_results(subject_ids, channel_id, logfile, results_directory)

if __name__ == "__main__":
    main()
