import os, csv, itertools

# --- Fixed hyperparameters ---
fixed_params = {
    'block_size': 128,
    'n_layer': 4,
}

# --- Hyperparameters to vary ---
iter_params = {
    'n_head': [4, 8],
    'n_embd': [128, 256],
    'batch_size': [8, 16],
    'max_iters': [1000, 2000],
    'dropout': [0.1, 0.2]
}

def generate_summary():
    keys = iter_params.keys()
    values = iter_params.values()
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    summary_data = []
    header = ['Exp_No', 'block_size', 'n_layer'] + list(keys) + ['Final_Val_Loss', 'Training_Time_Min', 'Out_Dir']
    summary_data.append(header)

    for i, combo in enumerate(combinations):
        out_dir_name = (
            f"out-g3-bs{fixed_params['block_size']}-nl{fixed_params['n_layer']}"
            f"-nh{combo['n_head']}-ne{combo['n_embd']}"
            f"-b{combo['batch_size']}-m{combo['max_iters']}-d{combo['dropout']}"
        )
        row = [
            i + 1,
            fixed_params['block_size'],
            fixed_params['n_layer'],
            combo['n_head'],
            combo['n_embd'],
            combo['batch_size'],
            combo['max_iters'],
            combo['dropout'],
            "No log",
            "No log",
            out_dir_name
        ]
        summary_data.append(row)
    return summary_data

def write_csv(data, filename):
    with open(filename, 'w', newline='') as f:
        csv.writer(f).writerows(data)

if __name__ == "__main__":
    data = generate_summary()
    write_csv(data, "experiment_summary.csv")
    print("✅ experiment_summary.csv created successfully!")
