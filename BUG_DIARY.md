# Bug diary

| # | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| 1 | `NameError: name 'max_length' is not defined` in the DataLoader cell | A typo (`max_lenght`) in the function definition, so the real name never existed | Corrected the spelling | Read the exact name in a NameError. The typo is usually in the line above. |
| 2 | Training cell ran for 5+ minutes with "CUDA is not available" | The Colab runtime was set to CPU | Runtime > Change runtime type > T4 GPU, then rerun | Print `device` at the top of every notebook. |
| 3 | `NameError: name 'result' is not defined` (also `runs2`) | Colab restarted and wiped all variables, and later cells were run on their own | Use Run all, or Run before, instead of running cells in isolation | Notebook state lives only in memory. |
| 4 | `KeyError: 'final_acc'` in the results cell | A leftover cell with a hard-coded `result = {...}` overwrote the real result dictionary | Deleted that cell | Never hard-code a variable that a training cell produces. |
| 5 | Teacher flagged the SST-2 graph: x-axis showed fractional epochs (0.5, 1.5, ...) | Default matplotlib ticks on a 3-epoch run | Whole-epoch ticks, annotations, and a stated y-axis range | Set the ticks yourself. Default axes can mislead. |
