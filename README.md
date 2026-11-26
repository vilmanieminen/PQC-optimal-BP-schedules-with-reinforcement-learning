
## Optimal BP scheduling with belief propagation


These notebooks test if reinforcement learning can improve belief proagation scheduling

Keep all the files together in the same folder.

Required packages are numpy, matplotlib and jupyterlab. I chose to not use any other packages since the decoder and Q-tables use mostly just array operations and the neural network model was simple enough.

Run parts in order:
    - Part A: baseline BP comparison
    - Part B: tests effects of random schedules
    - Part C: RL-based scheduling with a Q-tables, separate models for each BB code
    - Part D: Train a RL agent that can be used on a mixture of Tanner graphs
    - Part E: Test the model trained in part D on how it generalizes

Parts D and E are implementd in two ways: a small MLP model and a shared Q-table. Run the NN notebooks first, and the table notebooks second.

Mode "smoke" is a quick check, "final" is a full sweep over all parameters.

I used ChatGPT to optimize and write the code.