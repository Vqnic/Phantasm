# Phantasm - An Adversarial AI Lab
> Phantasm is an application designed to generate and benchmark models against adversarial attacks in a consistent environment.

## Adversarial Attacks
Adversarial attacks describe malicious input is fed into a model to cause it to behave in an unintended way, such as misclassify something it otherwise would not struggle with. These malicious inputs are known as [adversarial examples](https://openai.com/index/attacking-machine-learning-with-adversarial-examples/).

| Clean Image Before Attack | Image After Applying PGD |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/03494f43-ea84-4efd-b8fe-92788a6065c9" alt="A normal image from IMAGENETV2" /> | <img src="https://github.com/user-attachments/assets/0dac85ad-1c5c-4fdd-982b-e3dfb20930e0" alt="An image from IMAGENETV2 with PGD perturbations applied" /> |
| *Correctly classified by RESNET-18 as a Tench* | *Incorrectly classified by RESNET-18 as a Miniature Poodle* |

Not all adversarial examples are immediately obvious, which makes them particularly concerning.

### Reason For Creating This
Adversarial attacks can cause real world harm by compromising [autonomous driving systems](https://openaccess.thecvf.com/content_cvpr_2018/papers/Eykholt_Robust_Physical-World_Attacks_CVPR_2018_paper.pdf), [medical imaging systems](https://www.science.org/doi/10.1126/science.aaw4399) and more. However, these techniques aren't always used by the bad guys. In order to defend against these attacks, it is important to evaluate a model's adversarial robustness and use adversarial training techniques. That is the function of this project.

## What Phantasm Does
- Specify a model and dataset
- Select from a suite of attacks
  - Allows you to specify exact parameters
- Provides a consistent environment for replicating experiments easily by saving exact parameters, seeds, etc.
- Enables generating adversarial examples in bulk
- Allows you to benchmark a specified model against your adversarial examples
  - Generates graphs and metrics on how your model performed against the clean baseline
  - Export generated images with ground truth labels for adversarial training
  - Visualize samples before and after perturbations were applied
- All in an interactive and intuitive GUI

### Built-In Datasets
Phantasm lets you input your own datasets, but we also provide some sets for you to use:
- [CIFAR-10 & CIFAR-100](https://cave.cs.toronto.edu/kriz/cifar.html)
- [IMAGENETV2](https://huggingface.co/datasets/vaishaal/ImageNetV2)
- [SVHN (Street View House Numbers)](https://ufldl.stanford.edu/housenumbers/)
- [ImageNet (ILSVRC 2012) validation set](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php), provided locally.

All datasets except ImageNet download automatically the first time they are used.

### Running Phantasm
Install the requirements:
```shell
python -m pip install -r requirements.txt
```

Start the worker and web interface together:
```shell
python -m src.main
```