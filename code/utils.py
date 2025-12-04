import os
import mne
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split


def get_training_test_data(directory,
                           train_test_split_ratio,
                           word_types,
                           selected_channel,
                           subject_ids,
                           scaling_factor,
                           seed,
                           number_of_epochs_for_averaging=1,
                           with_replacement=True,
                           target_samples_per_class=None,
                           figure_save_path=None,
                           normalization_stats_save_path=None):

    all_data, all_labels, label_mapping, times = load_all_meg_data(
        directory,
        word_types,
        selected_channel,
        subject_ids,
        scaling_factor
    )

    train_indices, test_indices = train_test_split(
        np.arange(len(all_labels)),
        test_size=train_test_split_ratio,
        random_state=seed, stratify=all_labels
    )

    train_data = all_data[train_indices]
    train_labels = all_labels[train_indices]
    test_data = all_data[test_indices]
    test_labels = all_labels[test_indices]

    # Apply averaging with replacement to the training data
    train_data, train_labels = average_epochs(
        subject_ids,
        train_data,
        train_labels,
        number_of_epochs_for_averaging,
        times,
        selected_channel,
        with_replacement=with_replacement,
        target_samples_per_class=target_samples_per_class,
        label_mapping=label_mapping,
        figure_save_path=figure_save_path
    )

    # Apply averaging without replacement to the test data
    test_data, test_labels = average_epochs(
        subject_ids,
        test_data,
        test_labels,
        number_of_epochs_for_averaging,
        times,
        selected_channel,
        with_replacement=False,
        label_mapping=label_mapping,
        figure_save_path=figure_save_path
    )

    # Normalizing training and test data
    mean = train_data.mean(axis=0, keepdims=True)
    std = train_data.std(axis=0, keepdims=True)
    std[std == 0] = 1.0  # Edge case

    if normalization_stats_save_path is not None:
        os.makedirs(os.path.dirname(normalization_stats_save_path), exist_ok=True)
        torch.save({'mean': mean, 'std': std, 'min': np.min(train_data), 'max': np.max(train_data)}, normalization_stats_save_path)
    train_data_scaled = (train_data - mean) / std
    test_data_scaled = (test_data - mean) / std

    print("Training data shape after averaging:", train_data.shape)
    print("Test data shape:", test_data.shape)
    return train_data_scaled, train_labels, test_data_scaled, test_labels


def load_all_meg_data(directory,
                      word_types,
                      selected_channel,
                      subject_ids,
                      scaling_factor,
                      tmin=-0.1,
                      tmax=0.8,
                      resample_freq=20):
    epochs_list = []
    labels_list = []
    label_mapping = {word: idx for idx, word in enumerate(word_types)}

    for file_name in os.listdir(directory):
        if file_name.endswith(".fif"):
            subject_id = int(file_name.split("_")[2])
            if subject_ids is not None and subject_id not in subject_ids:
                continue
            file_path = os.path.join(directory, file_name)
            epo = mne.read_epochs(file_path, preload=True, verbose="ERROR")
            epo.crop(tmin=tmin, tmax=tmax)
            epo.resample(sfreq=resample_freq)
            times = epo.times
            for label in word_types:
                try:
                    word_data = epo[label].get_data(picks=[selected_channel]) * scaling_factor
                    epochs_list.append(word_data)
                    labels_list.extend([label_mapping[label]] * len(word_data))
                except KeyError:
                    print(f"Label '{label}' not found in {file_name}")

    data_array = np.concatenate(epochs_list, axis=0)
    labels_array = np.array(labels_list)
    return data_array, labels_array, label_mapping, times


def average_epochs(subject_ids,
                   data,
                   labels,
                   number_of_epochs_for_averaging,
                   times,
                   selected_channel,
                   with_replacement,
                   target_samples_per_class=None,
                   label_mapping=None,
                   verbose=True,
                   figure_save_path=None):
    """
    Apply averaging to data, with or without replacement,
    Ensuring fixed samples for each class if specified.

    Parameters:
    - data: numpy array of shape (num_samples, 1, num_data_points)
    - labels: numpy array of shape (num_samples,)
    - number_of_epochs_for_averaging: int, number of epochs to average for each new sample
    - with_replacement: bool, whether to sample with replacement
    - target_samples_per_class: int, fixed number of samples to generate per class (optional)
    - verbose: bool, whether to log detailed information about the process (default: False)

    Returns:
    - averaged_data: numpy array of averaged data
    - averaged_labels: numpy array of labels corresponding to averaged data
    """
    averaged_data = []
    averaged_labels = []
    unique_labels = np.unique(labels)
    reverse_label_mapping = {idx: word for word, idx in label_mapping.items()}

    for label in unique_labels:
        verbose_logged = False
        label_indices = np.where(labels == label)[0]
        label_data = data[label_indices]

        if target_samples_per_class is not None:
            num_samples_to_generate = target_samples_per_class
        else:
            num_samples_to_generate = len(label_data)

        if with_replacement:
            for _ in range(num_samples_to_generate):
                selected_indices = np.random.choice(
                    len(label_data),
                    size=number_of_epochs_for_averaging,
                    replace=True
                )
                averaged_sample = np.mean(label_data[selected_indices], axis=0)
                averaged_data.append(averaged_sample)
                averaged_labels.append(label)
                #if verbose and len(averaged_data) == 1 and figure_save_path is not None:
                if verbose and verbose_logged is False:
                    verbose_logged = True
                    plot_averaged_epoch_data(
                        subject_ids,
                        number_of_epochs_for_averaging,
                        times,
                        selected_channel,
                        with_replacement,
                        label_data,
                        selected_indices,
                        averaged_sample,
                        label,
                        reverse_label_mapping,
                        figure_save_path
                    )
        else:
            # Perform averaging without replacement
            if len(label_data) < number_of_epochs_for_averaging:
                raise ValueError(f"Not enough samples for averaging without replacement: "
                                 f"Class {label} has {len(label_data)} samples, but "
                                 f"{number_of_epochs_for_averaging} are required.")

            # Generate as many samples as possible without replacement
            shuffled_indices = np.random.permutation(len(label_data))
            shuffled_data = label_data[shuffled_indices]
            num_chunks = len(label_data) // number_of_epochs_for_averaging
            num_samples_to_generate = num_chunks
            for i in range(num_samples_to_generate):
                selected_indices = np.arange(
                    i * number_of_epochs_for_averaging,
                    (i + 1) * number_of_epochs_for_averaging
                )
                averaged_sample = np.mean(
                    shuffled_data[selected_indices],
                    axis=0
                )
                averaged_data.append(averaged_sample)
                averaged_labels.append(label)

        # Add logging for number of generated samples
        if verbose:
            print(
                f"Class {reverse_label_mapping[label]}: Actual Samples - {len(label_data)} "
                f"Generated Sample - "
                f"{len([lbl for lbl in averaged_labels if lbl == label])}"
            )

    return np.array(averaged_data), np.array(averaged_labels)


def plot_averaged_epoch_data(subject_ids,
                             number_of_epochs_for_averaging,
                             times,
                             channel_id,
                             with_replacement,
                             data,
                             selected_indices,
                             averaged_sample,
                             label,
                             reverse_label_mapping,
                             figure_save_path):
    """
    Plot the signals being averaged and the resulting averaged signal.

    Parameters:
    - data: The original data.
    - selected_indices: The indices of the signals being averaged.
    - averaged_sample: The resulting averaged signal.
    - label: The label of the class being plotted (for reference).
    """
    os.makedirs(figure_save_path, exist_ok=True)
    plt.figure(figsize=(12, 8))
    for idx in selected_indices:
        plt.plot(times, data[idx].squeeze(), alpha=0.5)
    plt.title(
        f"Epochs Being Averaged for Label : {reverse_label_mapping[label].capitalize()}, "
        f"Subject ID : {str(subject_ids[0])}, "
        f"Channel ID : {channel_id}, "
        f"Nr of Epochs for Avg : {number_of_epochs_for_averaging}, "
        f"With Replacement : {str(with_replacement)}"
    )

    plt.xlabel("Time (in ms)")
    plt.ylabel("Amplitude in Tesla")
    #plt.legend(loc="upper right", fontsize=8)
    plt.grid(True)
    plt.xticks(times)
    plt.tight_layout()
    path_to_save = (
        f"{figure_save_path}/"
        f"word_type_{reverse_label_mapping[label].lower()}_"
        f"averaging_epochs_{number_of_epochs_for_averaging}_"
        f"with_replacement_{str(with_replacement).lower()}_"
        f"original_data.png"
    )
    plt.savefig(
        f"{path_to_save}",
        dpi=200,
        bbox_inches='tight',
        pil_kwargs={"optimize": True}
    )
    plt.close()

    # Plot the averaged signal
    plt.figure(figsize=(12, 8))
    plt.plot(
        times,
        averaged_sample.squeeze(),
        color="red",
    )
    plt.title(
        f"Averaged Data for Label : {reverse_label_mapping[label].capitalize()}, "
        f"Subject ID : {str(subject_ids[0])}, "
        f"Channel ID : {channel_id}, "
        f"Nr of Epochs for Avg : {number_of_epochs_for_averaging}, "
        f"With Replacement : {str(with_replacement)}"
    )

    plt.xlabel("Time (in ms)")
    plt.ylabel("Amplitude in Tesla")
    #plt.legend()
    plt.grid(True)
    plt.xticks(times)
    plt.tight_layout()
    path_to_save = (
        f"{figure_save_path}/"
        f"word_type_{reverse_label_mapping[label].lower()}_"
        f"averaging_epochs_{number_of_epochs_for_averaging}_"
        f"with_replacement_{str(with_replacement).lower()}_"
        f"averaged_data.png"
    )
    plt.savefig(
        f"{path_to_save}",
        dpi=200,
        bbox_inches='tight',
        pil_kwargs={"optimize": True}
    )
    plt.close()


def plot_cross_validation_results(results, figure_save_path):
    os.makedirs(os.path.dirname(figure_save_path), exist_ok=True)
    fold_indices = np.arange(1, len(results['val_acc']) + 1)
    val_acc = results['val_acc']
    val_f1 = results['val_f1']

    # Calculate mean and std for Accuracy and F1 Score
    acc_mean = np.mean(val_acc)
    acc_std = np.std(val_acc)
    f1_mean = np.mean(val_f1)
    f1_std = np.std(val_f1)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.bar(
        fold_indices,
        val_acc,
        color='skyblue',
        edgecolor='black',
        alpha=0.7
    )
    plt.xlabel('Fold')
    plt.ylabel('Accuracy')
    plt.gca().set_title(
        f'Cross-Validation Accuracy\nMean: {acc_mean:.4f}, Std: {acc_std:.4f}',
        fontsize=12
    )
    plt.xticks(fold_indices)

    plt.subplot(1, 2, 2)
    plt.bar(
        fold_indices,
        val_f1,
        color='salmon',
        edgecolor='black',
        alpha=0.7
    )
    plt.xlabel('Fold')
    plt.ylabel('F1 Score')
    plt.gca().set_title(
        f'Cross-Validation F1 Score\nMean: {f1_mean:.4f}, Std: {f1_std:.4f}',
        fontsize=12
    )
    plt.xticks(fold_indices)
    plt.tight_layout()
    plt.savefig(
        figure_save_path,
        dpi=200,
        bbox_inches='tight',
        pil_kwargs={"optimize": True}
    )
    plt.close()

def save_subjectwise_results(subject_ids,
                             channel_id,
                             logfile,
                             results_dir):

    os.makedirs(f"{results_dir}", exist_ok=True)
    df = pd.read_csv(logfile, header=None)
    df.columns = ['subject_id', 'number_of_epochs_for_averaging', 'val_acc', 'val_f1', 'test_acc', 'test_f1']
    y_ticks = [round(i * 0.1, 2) for i in range(11)]

    for subject_id in subject_ids:
        df_filtered = df[df['subject_id'] == subject_id]
        plt.figure(figsize=(10, 6))
        plt.plot(df_filtered['number_of_epochs_for_averaging'], df_filtered['val_f1'], label="Cross Validation Mean F1 Score across all folds")
        plt.plot(df_filtered['number_of_epochs_for_averaging'], df_filtered['test_f1'], label='F1 Score on Unseen Data (Averaged without replacement)')

        plt.xlabel('Number of Epochs Averaged')
        plt.ylabel('F1 Score')
        plt.title(f'Subject ID = {subject_id}, Channel ID = {channel_id}')
        plt.legend(loc='upper left')

        plt.ylim(0.0, 1.0)
        plt.yticks(y_ticks)
        #plt.xticks(df_filtered['number_of_epochs_for_averaging'].unique().astype(int))
        plt.grid(True)
        plt.savefig(f"{results_dir}/subject_{subject_id}.png", dpi=300, bbox_inches='tight')
        plt.close()

