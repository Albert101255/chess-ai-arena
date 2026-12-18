# Algorithm Training & Benchmark Comparison

Trained both AIs on **20 games (3107 positions)** using 3 algorithms:

## TalBot (Best: **TD-Ridge**)
- **TD-Ridge** (MSE=14.6443->7.6917): **2W - 1D - 1L** (2.5/4.0 pts vs Baseline)
- **NeuralNet-MLP** (MSE=1.2405): **2W - 1D - 1L** (2.5/4.0 pts vs Baseline)
- **TD-MomentumSGD** (MSE=14.6443->6.4489): **1W - 1D - 2L** (1.5/4.0 pts vs Baseline)

## PetrosianBot (Best: **NeuralNet-MLP**)
- **TD-Ridge** (MSE=12.0559->7.4775): **2W - 2D - 0L** (3.0/4.0 pts vs Baseline)
- **NeuralNet-MLP** (MSE=1.3133): **3W - 1D - 0L** (3.5/4.0 pts vs Baseline)
- **TD-MomentumSGD** (MSE=12.0559->6.4812): **1W - 2D - 1L** (2.0/4.0 pts vs Baseline)

## Championship: TalBot (TD-Ridge) vs PetrosianBot (NeuralNet-MLP)
- **TalBot:** 1W - 0D - 3L
- **PetrosianBot:** 3W - 0D - 1L