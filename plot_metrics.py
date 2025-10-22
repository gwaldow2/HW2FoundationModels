import pandas as pd
import matplotlib.pyplot as plt
import glob

# Load CSVs
csv_files = sorted(glob.glob('results_gothic_char_*.csv'))
df_list = []
for f in csv_files:
    df = pd.read_csv(f, header=None)
    df.columns = ['dataset', 'num_train_chars', 'jsd', 'distinct_1', 'distinct_2','distinct_3']
    df_list.append(df)
df = pd.concat(df_list, ignore_index=True)

df = df.sort_values(by='num_train_chars')
plt.figure(figsize=(10, 6))

# JSD plot (lower is better)
plt.subplot(2, 1, 1)
plt.plot(df['num_train_chars'], df['jsd'], marker='o', label='JSD')
plt.xlabel("Training Dataset Size (characters)")
plt.ylabel("JSD")
plt.title("JSD vs Dataset Size")
plt.grid(True)
plt.legend()

# Distinct-n plot (higher is better)
plt.subplot(2, 1, 2)
plt.plot(df['num_train_chars'], df['distinct_1'], marker='o', label='Distinct-1')
plt.plot(df['num_train_chars'], df['distinct_2'], marker='s', label='Distinct-2')
plt.plot(df['num_train_chars'], df['distinct_3'], marker='^', label='Distinct-3')
plt.xlabel("Training Dataset Size (characters)")
plt.ylabel("Distinct-n")
plt.title("Distinct-n vs Dataset Size")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("gothic_char_metrics_plot.png")
plt.show()
