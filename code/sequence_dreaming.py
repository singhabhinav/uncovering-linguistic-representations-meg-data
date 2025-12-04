import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import sys
import argparse

class FullyConnectedNet(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        dropout_probability=0.3
    ):
        super(FullyConnectedNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_probability)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc3(x)
        return x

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


def sequence_dreaming(
    model_checkpoint,
    normalization_stats,
    output_plot_path,
    target_class,
    target_class_index
):
    model_state_dict = torch.load(model_checkpoint)
    train_stats = torch.load(normalization_stats)

    model = Conv1DNet(
        num_classes = 4,
        dropout_probability = 0.1
    )
    model.load_state_dict(model_state_dict)
    model.eval()

    train_mean = train_stats['mean']
    train_std = train_stats['std']
    #clamp_min = train_stats['min']
    #clamp_max = train_stats['max']

    train_mean_tensor = torch.tensor(train_mean.squeeze(), dtype=torch.float32)
    train_std_tensor = torch.tensor(train_std.squeeze(), dtype=torch.float32)

    input_sequence = torch.full(
        (1, 18),
        fill_value=0.0,
        requires_grad=True
    )

    input_sequence.data = train_mean_tensor + torch.randn_like(input_sequence) * train_std_tensor
    #input_sequence.data.clamp_(clamp_min, clamp_max)

    optimizer = optim.AdamW([input_sequence], lr=0.01)
    num_iterations = 100

    alpha_smoothness = 1e-2
    alpha_amplitude = 1e-2
    alpha_diversity = 1e-3

    previous_score = None
    previous_loss = None
    patience = 10
    target_threshold = 1e-2
    loss_threshold = 1e-2
    patience_counter = 0

    for iteration in range(num_iterations):
        optimizer.zero_grad()

        output = model(input_sequence)
        target_score = output[0, target_class_index]
        loss = -target_score

        input_sequence_reshaped = input_sequence.unsqueeze(1)
        diff = input_sequence_reshaped[:, :, 1:] - input_sequence_reshaped[:, :, :-1]
        smoothness_loss = torch.sum(diff ** 2) / diff.numel()
        amplitude_loss = torch.sum(input_sequence ** 2)

        loss += alpha_smoothness * smoothness_loss
        loss += alpha_amplitude * amplitude_loss

        loss.backward()
        optimizer.step()

        #input_sequence.data.clamp_(clamp_min, clamp_max)

        if previous_score is not None:
            score_change = abs(target_score.item() - previous_score)
            loss_change = abs(loss.item() - previous_loss)

            if loss_change < loss_threshold and score_change < target_threshold:
                patience_counter += 1
            else:
                patience_counter = 0

        if patience_counter >= patience:
            print(f"Early stopping at iteration {iteration}, target score change "
                      f"and loss change were both less than the thresholds for {patience} iterations.")
            break

        previous_score = target_score.item()
        previous_loss = loss.item()

        print(f"Iteration {iteration}, Loss: {loss.item():.4f}, Target Score: "
              f"{target_score.item():.4f}")

    optimized_sequence = input_sequence.detach().numpy()
    denormalized_sequence = (optimized_sequence * train_std) + train_mean
    denormalized_sequence = denormalized_sequence.squeeze()

    plt.figure(figsize=(12, 6))
    timesteps = range(denormalized_sequence.shape[0])
    tick_values = range(int(-0.1 * 100), int(0.8 * 100), int(0.05 * 100))
    tick_values = [tick_value / 100 for tick_value in tick_values]

    plt.plot(
        tick_values,
        denormalized_sequence,
        color="red"
    )
    plt.xlabel('Time (in ms)')
    plt.ylabel('Amplitude in Tesla')
    plt.title(f'Sequence Dreaming: MEG Sequence for Class {target_class.capitalize()}')
    plt.xticks(tick_values)
    plt.grid(True)
    plt.savefig(output_plot_path)
    plt.close()

def main():
    parser = argparse.ArgumentParser(
        description=""
    )
    parser.add_argument(
        '--model_checkpoint', 
        type=str, 
        required=True, 
        help="Path to the model checkpoint file."
    )
    parser.add_argument(
        '--normalization_stats', 
        type=str, 
        required=True, 
        help="Path to the normalization stats file."
    )
    parser.add_argument(
        '--output_plot', 
        type=str, 
        required=True, 
        help="Path to save the output plot."
    )
    parser.add_argument(
        '--target_class', 
        type=str, 
        required=True, 
        choices=["NOUN", "VERB", "ADJ", "PROPN"], 
        help="Target class to optimize for."
    )

    args = parser.parse_args()

    word_types = ["NOUN", "VERB", "ADJ", "PROPN"]
    target_class_index = word_types.index(args.target_class)

    sequence_dreaming(
        args.model_checkpoint, 
        args.normalization_stats, 
        args.output_plot, 
        args.target_class, 
        target_class_index
    )

if __name__ == "__main__":
    main()

