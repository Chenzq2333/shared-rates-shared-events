# Simulation settings

The finite-sample comparison fits the models on the same training pairs and scores them on the same 2,000 fresh test pairs within each replicate. Each of the six scenarios has 80 replicates at training sizes 100, 400 and 1,600. The fixed-margin fit reuses the original seeds and checks the data against the corresponding fit. The population calculation uses a probability sum rather than a Monte Carlo sample.

The bootstrap experiment has 14 settings, 400 observed samples per setting and 399 bootstrap samples per observed sample. The smoke test is for execution only. See the settings and seeds in fitting_study.py and bootstrap_revision.py. The protocol digest recorded by the two simulation scripts identifies this note for the bootstrap and fixed-margin experiments.
