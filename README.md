# Toilet Tissue-ness Game 🧻

[![Latest Release](https://img.shields.io/github/v/release/taka-sho-1231/toilet-tissue-ness?display_name=tag)](https://github.com/taka-sho-1231/toilet-tissue-ness/releases/latest)
[![Stars](https://img.shields.io/github/stars/taka-sho-1231/toilet-tissue-ness)](https://github.com/taka-sho-1231/toilet-tissue-ness/stargazers)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](#setup)
[![Contributing](https://img.shields.io/badge/Contributing-Guide-informational)](./CONTRIBUTING.md)

Don't think. Feel the toilet-tissue-ness.

Five random photos appear. Guess which one a pretrained ResNet thinks looks most like toilet tissue.

![Five random photos from a round of the game](docs/play.png)

## Setup

**Requirements:** Python 3.10+

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

This installs the default PyTorch build. For GPU support, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Play

Open `play.ipynb` and run all cells. Look at the five images, then guess which one the model will score highest.

## How It Works

- Model: ResNet50, pretrained on ImageNet
- Target class: 999 (`toilet tissue`, `toilet paper`, `bathroom tissue`)
- Score: the model's probability for that class
- Goal: pick the image with the highest score

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md) (Japanese and English). Please open pull requests against `dev`. Issues are welcome.

## Future Ideas

- A pygame version with a standalone window
- Other categories, such as cats vs dogs
- Other models, such as VGG16 or MobileNet, and a comparison of their scores
