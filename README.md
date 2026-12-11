# Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models

This is the code base for the above titled paper submitted to AAAI-27, by Gennaro Gala, Johannes C. Thiele and Xin Wang ([Axelera AI](https://axelera.ai)).  

```bib
@inproceedings{gala2027pretraining,
  title     = {Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models},
  author    = {Gala, Gennaro and Thiele, Johannes C. and Wang, Xin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

> ***Note***: The code base here is for the purposes of reproduction of experiments in the paper only; the authors assume no responsibility in support for further usage beyond the scope of reproducibility.  

### Run all experiments

All configurations are specified in `configurations.py`.  
Point to existing `RESULTS_DIR_ROOT` to skip already run experiments.  
Run by the following script:
```sh
./run_all.sh
```

### Create all figures for the paper

All parameters for printing media are specified in `visualization.py`.  
Run by the following script:
```sh
python make_figures.py
```