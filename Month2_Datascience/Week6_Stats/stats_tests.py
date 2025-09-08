# Week 6 – Stats & Testing starter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Load A/B sample
df = pd.read_csv("../data/ab_test_sample.csv")

# Two-sample proportion z-test (approx) or t-test on conversions as numeric
groupA = df[df["group"]=="A"]["converted"]
groupB = df[df["group"]=="B"]["converted"]

# Proportions
pA = groupA.mean()
pB = groupB.mean()
nA, nB = groupA.size, groupB.size
p_pool = (groupA.sum() + groupB.sum()) / (nA + nB)
se = np.sqrt(p_pool*(1-p_pool)*(1/nA + 1/nB))
z = (pB - pA)/se
pval = 2*(1 - stats.norm.cdf(abs(z)))

print(f"A/B conversion A={pA:.4f} (n={nA}), B={pB:.4f} (n={nB})")
print(f"Two-proportion z-test: z={z:.3f}, p={pval:.4g}")

with open("ab_test_results.txt","w") as f:
    f.write(f"A/B conversion A={pA:.4f} (n={nA}), B={pB:.4f} (n={nB})\n")
    f.write(f"Two-proportion z-test: z={z:.3f}, p={pval:.4g}\n")

# Chi-squared test of independence between group and converted
contingency = pd.crosstab(df["group"], df["converted"])
chi2, p, dof, exp = stats.chi2_contingency(contingency)
print("\nChi-squared test:")
print("Contingency:\n", contingency)
print(f"chi2={chi2:.3f}, dof={dof}, p={p:.4g}")

with open("chi2_results.txt","w") as f:
    f.write("Contingency:\n")
    f.write(str(contingency))
    f.write(f"\nchi2={chi2:.3f}, dof={dof}, p={p:.4g}\n")

# Simulate normal and Poisson samples & visualize
np.random.seed(0)
norm_samp = np.random.normal(loc=50, scale=10, size=1000)
pois_samp = np.random.poisson(lam=5, size=1000)

plt.figure()
plt.hist(norm_samp, bins=30)
plt.title("Normal(50, 10^2) Sample")
plt.tight_layout()
plt.savefig("sim_normal_hist.png")
plt.close()

plt.figure()
plt.hist(pois_samp, bins=30)
plt.title("Poisson(5) Sample")
plt.tight_layout()
plt.savefig("sim_poisson_hist.png")
plt.close()

# 95% CI for mean of normal sample (assuming known variance unknown -> t-based)
mean = np.mean(norm_samp)
std = np.std(norm_samp, ddof=1)
n = len(norm_samp)
tcrit = stats.t.ppf(0.975, df=n-1)
moe = tcrit * std/np.sqrt(n)
ci_low, ci_high = mean - moe, mean + moe

with open("confidence_interval.txt","w") as f:
    f.write(f"Mean={mean:.3f}, Std={std:.3f}, n={n}\n")
    f.write(f"95% CI for mean: [{ci_low:.3f}, {ci_high:.3f}]\n")

print("Week 6 analysis complete.")
