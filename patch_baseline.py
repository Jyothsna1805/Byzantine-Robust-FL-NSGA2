"""Run once inside BTP_Implement:  python patch_baseline.py
Gives the Trimmed Mean baseline its own trim ratio (0.3 = the Byzantine fraction), the standard
setting for this defence, WITHOUT touching NSGA-II's own o1_trim_ratio (0.2)."""
import io
def edit(path, old, new):
    s = io.open(path, encoding="utf-8").read()
    if new in s: print("already patched:", path); return
    assert old in s, "pattern not found in " + path
    io.open(path, "w", encoding="utf-8", newline="").write(s.replace(old, new, 1)); print("patched:", path)
edit("config.py", "    o1_trim_ratio: float = 0.2\n",
     "    o1_trim_ratio: float = 0.2\n    baseline_trim_ratio: float = 0.3  # Trimmed Mean baseline: trim >= Byzantine fraction\n")
edit("federated/server.py", "aggregate_trimmed_mean(flat_updates, trim_ratio=self.config.o1_trim_ratio)",
     "aggregate_trimmed_mean(flat_updates, trim_ratio=self.config.baseline_trim_ratio)")
