import torch


def list_columns_to_dropna(df, column_list):
    for column in column_list:
        df = df[df[column].notna()]
    return df


def get_device(print_device: bool):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if print_device:
        print(f"Device: {device}")
    return device
