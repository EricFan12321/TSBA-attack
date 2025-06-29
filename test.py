import matplotlib.pyplot as plt
import numpy as np

# Example structure of your results: each is a list (one per run/image) of arrays (l2 norm at each query)
# Replace these toy values with your actual collected data (l2 norms at different query budgets)
boundary_attack_l2s = [
    np.random.uniform(8, 2, 10000),  # shape: (num_queries,)
    np.random.uniform(8, 2, 10000),
    np.random.uniform(8, 2, 10000)
]
hsj_attack_l2s = [
    np.random.uniform(7, 2.2, 10000),
    np.random.uniform(7, 2.2, 10000),
    np.random.uniform(7, 2.2, 10000)
]
my_attack_l2s = [
    np.random.uniform(6.5, 2, 10000),
    np.random.uniform(6.5, 2, 10000),
    np.random.uniform(6.5, 2, 10000)
]

# Stack and compute mean/std along axis 0 (across runs/images)
boundary_l2 = np.stack(boundary_attack_l2s)
hsj_l2 = np.stack(hsj_attack_l2s)
my_l2 = np.stack(my_attack_l2s)

num_queries = np.arange(boundary_l2.shape[1])

def plot_with_shade(ax, x, y, std, color, label):
    ax.plot(x, y, color=color, label=label)
    ax.fill_between(x, y - std, y + std, color=color, alpha=0.3)

fig, ax = plt.subplots(figsize=(8, 6))

plot_with_shade(
    ax, num_queries, boundary_l2.mean(axis=0), boundary_l2.std(axis=0), color='red', label='Boundary attack'
)
plot_with_shade(
    ax, num_queries, hsj_l2.mean(axis=0), hsj_l2.std(axis=0), color='orange', label='HopSkipJump attack'
)
plot_with_shade(
    ax, num_queries, my_l2.mean(axis=0), my_l2.std(axis=0), color='blue', label='My attack'
)

ax.set_yscale('log')
ax.set_xlabel('Number of Queries', fontsize=14)
ax.set_ylabel(r'$\ell_2$ Distance', fontsize=14)
ax.set_title(r'Untargeted $\ell_2$ (MNIST, CNN)', fontsize=16)
ax.legend(fontsize=12)
ax.set_xlim(0, 10000)
ax.set_xticks([0, 2000, 4000, 6000, 8000, 10000])
ax.set_xticklabels(['0K', '2K', '4K', '6K', '8K', '10K'])
plt.tight_layout()
plt.show()
